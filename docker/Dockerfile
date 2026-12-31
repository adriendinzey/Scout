# Postgres 17 carrying both extensions Scout measures against each other:
#   - Brindle  (filter-aware vector index, from its published package)
#   - pgvector (the baseline: HNSW post-filter and iterative scan)
#
# Both live in ONE database so the retrieval comparison in docs/EVALUATION.md
# runs over identical rows — a baseline on a different copy of the data proves
# nothing.
#
# Builder and runtime share the same postgres:17-bookworm base so the compiled
# .so matches the server ABI exactly.

# ---------------------------------------------------------------- builder ---
FROM postgres:17-bookworm AS builder

# Pinned deliberately. Scout's README and docs/STATUS.md say which versions produced
# its numbers; moving either is a decision with an eval re-run attached, not a chore,
# and they move together or not at all. docker-compose.yml names the image after
# Brindle's version, so that an image built before a move is never taken for the new one.
ARG BRINDLE_VERSION=0.5.0
# The commit that version's tag names, and the package its release built from it.
ARG BRINDLE_REF=bc83d275351216d86b55a592ac7d4806a51871b4
ARG BRINDLE_SHA256=28c8d082d109feffd6a11178de2ecdb9c0add3447c8ca95612f773ad48bb86b7
ARG PGVECTOR_REF=v1.0.0

# Brindle publishes for x86-64 alone. On another processor its library would install
# all the same, and only fail to load once the database started.
RUN test "$(dpkg --print-architecture)" = amd64 \
    || { echo "Scout's database image is for x86-64 only, as Brindle's package is" >&2; exit 1; }

# The build stops here if what came down is not the package named above. Checked in a step
# of its own, because the older builder takes `ADD --checksum` and does not look.
ADD https://github.com/adriendinzey/Brindle/releases/download/v${BRINDLE_VERSION}/brindle-${BRINDLE_VERSION}-pg17-linux-x86_64.tar.gz \
    /tmp/brindle.tar.gz
RUN echo "${BRINDLE_SHA256}  /tmp/brindle.tar.gz" | sha256sum -c -

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        postgresql-server-dev-17 build-essential ca-certificates git \
    && rm -rf /var/lib/apt/lists/*

# OPTFLAGS="" compiles for any x86-64 processor, not for the one that builds it.
RUN git clone --depth 1 --branch "${PGVECTOR_REF}" \
        https://github.com/pgvector/pgvector.git /tmp/pgvector \
    && cd /tmp/pgvector \
    && make OPTFLAGS="" \
    && make install DESTDIR=/out

# The package mirrors the paths Postgres installs to, as pgvector's install does here.
RUN tar -xzf /tmp/brindle.tar.gz -C /out \
    && echo "${BRINDLE_REF}" > /brindle-commit.txt

# ---------------------------------------------------------------- runtime ---
FROM postgres:17-bookworm

COPY --from=builder /out/usr/lib/postgresql/17/lib/     /usr/lib/postgresql/17/lib/
COPY --from=builder /out/usr/share/postgresql/17/extension/ /usr/share/postgresql/17/extension/
# Recorded so a running container can state exactly which Brindle it carries —
# the pinned commit those documents name is verifiable from the artifact itself.
COPY --from=builder /brindle-commit.txt /etc/brindle-commit.txt

# Runs once, on an empty data directory, as part of the official image's initdb.
COPY initdb/ /docker-entrypoint-initdb.d/
