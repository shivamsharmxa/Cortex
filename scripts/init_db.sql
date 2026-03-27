-- =============================================================================
-- PostgreSQL initialization script
-- Runs once on first container start via docker-entrypoint-initdb.d
-- =============================================================================

-- Enable pgvector for vector similarity search
CREATE EXTENSION IF NOT EXISTS vector;

-- Enable UUID generation functions (used by ORM models)
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Enable pg_trgm for trigram indexes
CREATE EXTENSION IF NOT EXISTS pg_trgm;

DO $$
BEGIN
    RAISE NOTICE 'Extensions loaded: vector=%, uuid-ossp=%, pg_trgm=%',
        (SELECT extversion FROM pg_extension WHERE extname = 'vector'),
        (SELECT extversion FROM pg_extension WHERE extname = 'uuid-ossp'),
        (SELECT extversion FROM pg_extension WHERE extname = 'pg_trgm');
END
$$;
