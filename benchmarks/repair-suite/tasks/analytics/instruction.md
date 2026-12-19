Fix `/workspace/count.sh` so it prints the event count for the active project.
The current script counts events from every project.

Read the single project ID from PostgreSQL (`psql -h db -U postgres`,
table `active(id int)`). ClickHouse at `http://events:8123/` stores one row
per event in `events(team UInt32)`, where `team` is the project ID.
The verifier creates both tables and supplies the rows when it runs.
