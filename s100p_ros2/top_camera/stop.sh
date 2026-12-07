#!/usr/bin/env bash
set -e
for unit in ddc-top-web ddc-top-target ddc-top-camera; do
    if systemctl is-active --quiet "$unit"; then
        systemctl stop "$unit"
    fi
done
echo "Stopped ddc-top-web, ddc-top-target, ddc-top-camera."
