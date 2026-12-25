# Development boundaries

Use only explicitly authorized, isolated test environments. Never execute project code on a production server or self-hosted runner, including their containers and virtual machines. Development hosts are also excluded except for the owner-approved [controlled local check](docs/trial.md#controlled-local-check). CPU testing does not authorize GPU access. Do not install drivers, change swap, mount filesystems, or deploy services.

Keep machine identifiers, local paths, account data, private workloads, raw logs and environment-specific results out of the repository and commit messages. Use synthetic fixtures. Document dependencies and preserve upstream attribution. Do not publish hardware compatibility claims without a separate review.
