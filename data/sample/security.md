# Security and privacy

Security is part of every Lumen Notes plan.

## Encryption

All data is encrypted in transit with TLS 1.2 or newer, and at rest with AES-256. Attachments are stored in object storage with server-side encryption and are only reachable through signed links that expire after 15 minutes.

## Accounts and sign-in

Users can sign in with email and password, Google, or a passkey. Two-factor authentication with an authenticator app can be required for a whole workspace by its owner. Business plan workspaces can enforce single sign-on through SAML or OIDC.

## Data location

Workspaces on the Business plan choose whether their data is stored in the EU (Frankfurt) or the US (Virginia). Other plans are stored in the EU by default.

## Backups and deletion

Databases are backed up every 6 hours and backups are kept for 30 days. When a workspace is deleted, its data is removed from live systems immediately and from backups within 30 days.

## Reporting a vulnerability

Report security issues to security@lumen-notes.example. We reply within 2 business days and do not take legal action against good-faith research.
