#!/bin/sh
# Virtual 1600x900 display + window manager, so the app is observed like a user would see it.
Xvfb :99 -screen 0 1600x900x24 >/tmp/xvfb.log 2>&1 &
sleep 2
openbox >/tmp/openbox.log 2>&1 &
sleep 1
