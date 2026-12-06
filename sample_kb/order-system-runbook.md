# Order system incident runbook

Kestrel Print Works is a made-up company. This document is sample data for the knowledge base.

The order system is the web application customers use to upload artwork and pay. It runs on two application servers behind a load balancer, with one database server and a nightly backup at 02:00.

## Severity levels

- Severity 1: customers cannot place orders. Respond within 15 minutes, at any hour.
- Severity 2: orders work but a feature is broken, for example proof previews. Respond within 2 hours in working time.
- Severity 3: cosmetic problems. Handle in the next planned release.

## First steps for a severity 1

1. Check the status page of the payment provider. If payments are down on their side, switch the shop to "pay on collection" mode in the admin panel and post a banner.
2. Check the load balancer health page. If one application server is unhealthy, restart it. Never restart both at once.
3. If the database is unreachable, call the on-call engineer. Do not restart the database yourself.
4. Write what you see and what you do in the incident channel as you go, with times.

## Who to call

The on-call engineer rota is on the staff portal under Operations. If the on-call engineer does not answer within 10 minutes, call the operations manager.

## Afterwards

Every severity 1 gets a written review within 5 working days. The review says what happened, how it was found, and what changes will stop it happening again. It does not name individuals.

## Restoring from backup

Backups are kept for 30 days. A restore takes about 40 minutes and loses everything since 02:00, so it needs the director's approval.
