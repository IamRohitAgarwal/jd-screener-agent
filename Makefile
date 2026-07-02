.PHONY: dev-db dev-backend dev-frontend test migrate lint

# Start only the PostgreSQL container
dev-db:
	docker compose up db -d

# Run the FastAPI dev server (requires .env and DB running)
dev-backend:
	cd backend && uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Run the Vite dev server
dev-frontend:
	cd frontend && npm run dev

# Run backend tests
test:
	cd backend && pytest --cov=app --cov-report=term-missing

# Apply Alembic migrations
migrate:
	cd backend && alembic upgrade head

# Generate a new Alembic migration (usage: make migration msg="add runs table")
migration:
	cd backend && alembic revision --autogenerate -m "$(msg)"

# Full stack via Docker Compose
up:
	docker compose up --build

down:
	docker compose down
