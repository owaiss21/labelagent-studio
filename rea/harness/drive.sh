#!/bin/sh
# usage: drive.sh NAME xdotool-args...   (run on the server; acts in the 'probe' container)
# Runs the xdotool command, waits, saves /runs/shots/NAME.png. Pure input/screenshot: observes the app as a user would.
name="$1"; shift
[ $# -gt 0 ] && docker exec probe xdotool "$@"
sleep "${WAIT:-2}"
docker exec probe shot.sh "/runs/shots/$name.png"
