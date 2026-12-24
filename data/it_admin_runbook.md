# IT Admin Runbook (IT team only)

This runbook is for the IT team of Northwind Labs. It describes admin procedures that other employees must not carry out themselves.

## Accounts

### Resetting a locked account
A locked account can be unlocked in the admin console under Directory, then Users. Verify the caller first with a video call, never by email. After unlocking, force a password change at the next sign-in.

### Offboarding a leaver
On the last working day, disable the account at 18:00 local time. Forward the mailbox to the manager for 30 days, then archive it. Recover the laptop within 5 working days and wipe it with the Sentinel erase profile.

## Infrastructure

### Admin access
Production admin access is granted through the Bastion host bastion-eu-2 only. Each admin session is limited to 4 hours and is recorded. Break-glass credentials are kept in the sealed vault named Aurora and every use is reviewed by the security lead within 24 hours.

### Backup schedule
Databases are backed up every 6 hours to the Frankfurt region. Backups are kept for 35 days. A restore test is run on the first Monday of every month.

### Patch windows
Servers are patched on Wednesdays between 02:00 and 04:00 UTC. Critical security patches must be applied within 48 hours of release, outside the normal window if needed.

## Licences

### Software licences
The company holds 220 seats of the design suite and 180 are in use. Unused seats are reclaimed after 60 days without a sign-in. Licence renewals are due on November 15.
