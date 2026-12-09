# IT Error Code Reference

## How to use this reference
Every error shown by a company system starts with ERR- followed by four digits. The first two digits name the area: 61 for the VPN, 62 for signing in, 63 for laptops and other devices, and 64 for the network, email and printing. Find the code below, follow the fix, and only contact the service desk if the fix does not work.

## VPN errors
ERR-6101 means the VPN certificate has expired; renew it in the self-service portal, then restart the VPN client.

ERR-6104 means the VPN certificate is not valid yet, which almost always means the laptop clock is wrong; turn on automatic date and time and connect again.

ERR-6110 means the VPN client version is outdated; install the latest version from the software centre.

ERR-6114 means the network is blocking the VPN port; switch the client to TCP fallback mode or connect through a mobile hotspot.

ERR-6140 means the VPN gateway is unreachable; check the IT status page for an outage before opening a ticket.

ERR-6141 means the VPN session timed out after 12 hours; reconnect and sign in again.

ERR-6144 means the VPN profile is missing from the client; reinstall the profile from the software centre.

## Sign-in errors
ERR-6201 means the account is locked after five failed sign-in attempts; it unlocks by itself after 30 minutes.

ERR-6204 means the password has expired; choose a new one on the password portal, since passwords expire every 180 days.

ERR-6210 means the new password does not meet the policy; use at least 14 characters and none of your last 10 passwords.

ERR-6214 means the multi-factor prompt timed out; approve the prompt in the authenticator app within 60 seconds.

ERR-6240 means no multi-factor device is registered; register a new phone at the security desk with a photo ID.

ERR-6241 means the single sign-on session expired; close the browser completely and sign in again.

ERR-6244 means the account is disabled, usually because a contract ended; ask your manager to raise an access request.

## Device errors
ERR-6301 means the laptop is not enrolled in device management; run the enrolment app from your welcome email.

ERR-6304 means disk encryption is turned off; turn it on in the security settings and keep the laptop plugged in until it finishes.

ERR-6310 means the operating system version is no longer supported; install all pending updates and restart.

ERR-6314 means the antivirus definitions are more than 7 days old; run a manual update from the antivirus window.

ERR-6340 means the device certificate was revoked, usually after the laptop was reported lost; bring the laptop to the IT desk.

ERR-6341 means the firewall is turned off; turn it back on, because the laptop is blocked from internal systems until you do.

ERR-6344 means the disk is almost full; delete files or move them to cloud storage until at least 10 GB is free.

## Network, email and printing errors
ERR-6401 means the Wi-Fi profile is missing; connect to the Onboarding network once and install the profile.

ERR-6404 means the DNS lookup failed; clear the DNS cache or restart the laptop.

ERR-6410 means the web proxy blocked the site because of company policy; ask for an exception through the service desk.

ERR-6414 means the mailbox has reached its 50 GB limit; archive old mail to free space.

ERR-6440 means an attachment was blocked because its file type is not allowed; share the file through cloud storage instead.

ERR-6441 means the printer queue is paused; ask the office manager to restart the queue.

ERR-6444 means the software licence has expired; ask your manager to renew it in the software centre.

## Contacting the service desk
If a fix does not work, open a ticket with the error code, what you were doing and the time it happened. The service desk answers from 08:00 to 20:00 on working days.
