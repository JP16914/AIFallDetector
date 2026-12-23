# Database (planned)

PostgreSQL. Tables are defined by the backend's ORM models and changed only through Alembic
migrations in `backend/migrations/`. This folder holds what surrounds the schema:

```
database/
├── README.md               # schema overview / ERD (keep in sync with migrations)
├── init/                   # SQL run once when the container is first created (extensions, roles)
├── seeds/                  # dev/demo data
├── scripts/                # backup, restore, reset-dev
└── backups/                # local dumps (gitignored)
```
