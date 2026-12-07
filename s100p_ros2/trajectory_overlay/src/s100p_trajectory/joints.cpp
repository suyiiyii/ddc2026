#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <hardware_interface/system_interface.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

namespace s100p_trajectory {
using hardware_interface::CallbackReturn;
using hardware_interface::return_type;
using Joints = sensor_msgs::msg::JointState;
using Diagnostics = diagnostic_msgs::msg::DiagnosticArray;
using Values = std::array<double, 6>;

class EncoderJoints final : public hardware_interface::SystemInterface {
public:
  CallbackReturn on_init(const hardware_interface::HardwareInfo &info) override {
    if (SystemInterface::on_init(info) != CallbackReturn::SUCCESS ||
        info.joints.size() != names_.size()) return CallbackReturn::ERROR;
    for (size_t i = 0; i < names_.size(); ++i) {
      if (info.joints[i].name != names_[i]) return CallbackReturn::ERROR;
    }
    q_.fill(std::numeric_limits<double>::quiet_NaN());
    dq_ = command_ = q_;
    node_ = std::make_shared<rclcpp::Node>(
        "s100p_encoder_joints", rclcpp::NodeOptions().use_global_arguments(false));
    executor_.add_node(node_);
    auto qos = rclcpp::SensorDataQoS().keep_last(1);
    feedback_ = node_->create_subscription<Joints>("/feedback/joint_states", qos,
        [this](const Joints &msg) { receive(msg); });
    motors_ = node_->create_subscription<Diagnostics>("/feedback/motor_status", qos,
        [this](const Diagnostics &msg) {
          motor_stamp_ = rclcpp::Time(msg.header.stamp).seconds();
          enabled_ = std::all_of(names_.begin(), names_.end(), [&](const auto &name) {
            return std::any_of(msg.status.begin(), msg.status.end(), [&](const auto &drive) {
              return drive.name == name && drive.level == drive.OK &&
                std::any_of(drive.values.begin(), drive.values.end(), [](const auto &kv) {
                  return kv.key == "enabled" && (kv.value == "True" || kv.value == "true");
                });
            });
          });
        });
    status_ = node_->create_subscription<Diagnostics>("/feedback/arm_status", qos,
        [this](const Diagnostics &msg) {
          arm_stamp_ = rclcpp::Time(msg.header.stamp).seconds();
          normal_ = msg.status.size() == 1 && msg.status.front().level == msg.status.front().OK;
        });
    driver_ = node_->create_publisher<Joints>("/control/joint_states", rclcpp::QoS(1));
    outgoing_.name.assign(names_.begin(), names_.end());
    outgoing_.position.resize(names_.size());
    return CallbackReturn::SUCCESS;
  }

  std::vector<hardware_interface::StateInterface> export_state_interfaces() override {
    std::vector<hardware_interface::StateInterface> states;
    for (size_t i = 0; i < names_.size(); ++i) {
      states.emplace_back(names_[i], "position", &q_[i]);
      states.emplace_back(names_[i], "velocity", &dq_[i]);
    }
    return states;
  }

  std::vector<hardware_interface::CommandInterface> export_command_interfaces() override {
    std::vector<hardware_interface::CommandInterface> commands;
    for (size_t i = 0; i < names_.size(); ++i)
      commands.emplace_back(names_[i], "position", &command_[i]);
    return commands;
  }

  return_type perform_command_mode_switch(const std::vector<std::string> &start,
                                          const std::vector<std::string> &stop) override {
    auto count = [&](const auto &interfaces) {
      return std::count_if(names_.begin(), names_.end(), [&](const auto &n) {
        return std::find(interfaces.begin(), interfaces.end(), n + "/position") != interfaces.end();
      });
    };
    if (count(stop)) claimed_ = false;
    auto starting = count(start);
    if (starting == 0) return return_type::OK;
    if (starting != 6 || !ready()) return return_type::ERROR;
    command_ = q_;
    claimed_ = true;
    return return_type::OK;
  }

  CallbackReturn on_deactivate(const rclcpp_lifecycle::State &) override {
    claimed_ = false;
    return CallbackReturn::SUCCESS;
  }

  return_type read(const rclcpp::Time &, const rclcpp::Duration &) override {
    executor_.spin_some();
    return return_type::OK;
  }

  return_type write(const rclcpp::Time &, const rclcpp::Duration &) override {
    if (!claimed_) return return_type::OK;
    if (!ready() || !std::all_of(command_.begin(), command_.end(), [](double x) {return std::isfinite(x);})) {
      // Stop forwarding commands but keep the component loaded; returning ERROR here
      // unconfigures the hardware until the whole endpoint is restarted.
      claimed_ = false;
      return return_type::OK;
    }
    std::copy(command_.begin(), command_.end(), outgoing_.position.begin());
    outgoing_.header.stamp = node_->now();
    driver_->publish(outgoing_);
    return return_type::OK;
  }

private:
  void receive(const Joints &msg) {
    Values q, dq;
    if (msg.position.size() != msg.name.size() || msg.velocity.size() != msg.name.size()) return;
    for (size_t i = 0; i < names_.size(); ++i) {
      auto it = std::find(msg.name.begin(), msg.name.end(), names_[i]);
      if (it == msg.name.end()) return;
      const size_t k = std::distance(msg.name.begin(), it);
      q[i] = msg.position[k];
      dq[i] = msg.velocity[k];
      if (!std::isfinite(q[i]) || !std::isfinite(dq[i])) return;
    }
    q_ = q;
    dq_ = dq;
    joint_stamp_ = rclcpp::Time(msg.header.stamp).seconds();
  }

  bool ready() const {
    const double now = node_->now().seconds();
    // PiPER-X CAN arm_status updates at ~5 Hz (~200 ms period); allow 1.2 s freshness
    // and 50 ms clock jitter so brief scheduling blips never silently drop claimed_.
    auto fresh = [now](double t) {return t > 0 && (now - t) >= -0.05 && (now - t) <= 1.20;};
    const bool ok = enabled_ && normal_ && fresh(joint_stamp_) && fresh(motor_stamp_) && fresh(arm_stamp_);
    if (!ok) {
      RCLCPP_WARN_THROTTLE(
          node_->get_logger(), *node_->get_clock(), 1000,
          "EncoderJoints not ready: enabled=%d normal=%d age_ms=(j=%.0f, m=%.0f, a=%.0f)",
          int(enabled_), int(normal_),
          (now - joint_stamp_) * 1000.0, (now - motor_stamp_) * 1000.0, (now - arm_stamp_) * 1000.0);
    }
    return ok;
  }

  const std::array<std::string, 6> names_{"joint1","joint2","joint3","joint4","joint5","joint6"};
  Values q_, dq_, command_;
  bool claimed_ = false, enabled_ = false, normal_ = false;
  double joint_stamp_ = 0, motor_stamp_ = 0, arm_stamp_ = 0;
  rclcpp::Node::SharedPtr node_;
  rclcpp::executors::SingleThreadedExecutor executor_;
  rclcpp::Subscription<Joints>::SharedPtr feedback_;
  rclcpp::Subscription<Diagnostics>::SharedPtr motors_, status_;
  rclcpp::Publisher<Joints>::SharedPtr driver_;
  Joints outgoing_;
};
}
PLUGINLIB_EXPORT_CLASS(s100p_trajectory::EncoderJoints, hardware_interface::SystemInterface)
