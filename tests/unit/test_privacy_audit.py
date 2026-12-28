"""The two hard constraints that fail silently, asserted rather than trusted.

No personal data stored or displayed, and no Inside Airbnb data in the repo.
Both break without a symptom: a stray `host_name` column returns perfectly
correct rows, and a committed CSV passes every other test in the suite. By the
time either is noticed it is in the git history, which is the one place a
mistake cannot be taken back from.

So this module is the audit `docs/DATA.md` section 6 promises, and it is a *unit*
test on purpose: the schema check that already exists needs Postgres, while
everything here reads text -- the migrations, the loader's own statements,
`docs/DATA.md`, `git check-ignore` -- so it runs in well under a second with no
database, in the fast job every PR waits on first.

Two rules the scans follow, because both have an obvious wrong version:

**A comment is not a column.** The migrations and the loader spell out
`host_id, host_name, ...` in prose, in order to explain that they are dropped. A
scan that cannot tell that apart from `CREATE TABLE` fires on the very code that
proves the point, and gets deleted. SQL comments and single-quoted literals are
stripped; Python docstrings and the one list that names the columns are skipped.

**A scan that finds nothing may just be broken.** Each scanner here is pointed
at a planted violation as well as at the repo, because a scanner that cannot
fail still reads like coverage.
"""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
from collections import UserDict
from collections.abc import Iterator, Mapping
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, get_args

import pytest
from langchain_core.tracers import langchain as langchain_tracer
from langsmith import utils as langsmith_utils

from scout.config import SearchMode, get_settings
from scout.data.document import NAME_PLACEHOLDER, ListingText, ReviewText, build_doc_text

# Private on purpose, and imported anyway: these two tuples *are* the set of
# columns the loader writes, and an audit that retyped them would be asserting
# against its own copy. Renaming one breaks this import, which is the intended
# failure -- quieter than a scan that silently stops matching anything.
from scout.data.load import _LISTING_COLUMNS, _REVIEW_COLUMNS
from scout.data.parsers import DROPPED_PERSONAL_COLUMNS
from scout.graph import build
from scout.graph.agent import run_agent
from scout.graph.build import build_graph, run_query
from scout.graph.evidence import fetch_evidence
from scout.graph.parse import ParseAttempt, ParseResult, UngroundedValue, UnsupportedConstraint
from scout.graph.relaxation import AppliedRelaxation, MoveBound
from scout.graph.state import (
    Answer,
    AnswerTimes,
    GuestQuote,
    Recommendation,
    RunContext,
    RunResult,
    Services,
    ToolCall,
    ToolRefusal,
)
from scout.graph.trace import (
    POSTABLE,
    REDACTED_EXPLANATION,
    REDACTED_NAME,
    REDACTED_QUOTE,
    REDACTED_REASON,
    REDACTED_SEARCH,
    Each,
    LookupNames,
    filters_to_json,
    redact_for_posting,
    render_run,
    run_to_json,
)
from scout.llm.backend import ToolResultBlock
from scout.llm.fake_backend import FakeBackend, json_turn, text_turn, tool_use_turn
from scout.llm.pricing import Usage
from scout.llm.usage import UsageAccumulator
from scout.retrieval.filters import Filters, NearFilter
from scout.retrieval.ranking import RankedListing
from scout.retrieval.search import Attempt, BranchRun, Candidate
from scout.tools import TOOLS, call_tool
from tests.unit.tool_fakes import (
    NO_ANSWER,
    NO_TIME,
    SETTINGS,
    VOCABULARY,
    FakeListings,
    answer_turn,
    candidate,
    context,
    every_tool_answered,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src" / "scout"
MIGRATIONS = REPO_ROOT / "migrations"
DATA_DOC = REPO_ROOT / "docs" / "DATA.md"
PR_TEMPLATE = REPO_ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md"
BUG_TEMPLATE = REPO_ROOT / ".github" / "ISSUE_TEMPLATE" / "bug_report.yml"

#: The one name in the `host_*` family that is kept. It describes the listing's
#: service level, not a person, and it is a filter guests actually use
#: (docs/DATA.md section 4). Named here so that tightening the pattern below
#: into "drop anything starting with host_" fails instead of silently deleting
#: a working filter.
KEPT_HOST_COLUMN = "host_is_superhost"

#: Where `DROPPED_PERSONAL_COLUMNS` may be written out in full: the assignment
#: that exists in order to refuse those columns. Everywhere else in `src/`, one
#: of these names in a string literal is a column being written.
DECLARATION_SITES = frozenset({"DROPPED_PERSONAL_COLUMNS"})

#: Corpus-shaped file endings. docs/DATA.md section 3 forbids the CSVs, anything
#: derived in bulk from them, and the embeddings -- a vector per listing is
#: derived data, and redistributing it is still redistributing the corpus. The
#: compressed forms are spelled out because the source ships `.csv.gz`, whose
#: `Path.suffix` is only `.gz`.
CORPUS_SUFFIXES = frozenset(
    {
        ".csv",
        ".csv.gz",
        ".tsv",
        ".tsv.gz",
        ".parquet",
        ".dump",
        ".sql.gz",
        ".npy",
        ".npz",
        ".pkl",
        # An embedding saved by torch, and the other ways a bulk file is
        # compressed or dumped.
        ".pt",
        ".safetensors",
        ".csv.bz2",
        ".csv.xz",
        ".csv.zip",
        ".tsv.bz2",
        ".tsv.xz",
        ".sql.bz2",
        ".sql.xz",
        ".backup",
        # Archives and single-file databases: any of them can carry the corpus
        # whole, and Scout tracks none for a legitimate reason.
        ".zip",
        ".tar",
        ".sqlite",
        ".sqlite3",
    }
)

# Literals and comments in one pass, so whichever starts first wins. Stripped in
# two passes, comments first, a ` -- ` inside a quoted literal (migration 0002
# has them) is taken for a comment and eats the closing quote, and the literal
# pattern then swallows the real DDL up to the next quote -- a column after it
# goes unseen. Postgres escapes a quote by doubling it, so a literal runs to the
# first unpaired quote. Dollar-quoting is not used anywhere in Scout's SQL; if it
# ever is, the migration scan has to learn about it.
_SQL_NOT_EXECUTABLE = re.compile(r"'(?:[^']|'')*'|--[^\n]*|/\*.*?\*/", re.DOTALL)

_HAS_DOCSTRING = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def _personal_column_pattern(names: frozenset[str]) -> re.Pattern[str]:
    """Match any of `names` as a whole word.

    Whole-word, so `host_id` does not also match a column legitimately named
    `source_host_identifier`, and so `reviewer_id` is found inside
    `COPY t (listing_id, reviewer_id)` where a substring search on the bare name
    would be swamped by `_id`.
    """
    return re.compile(r"\b(?:" + "|".join(re.escape(name) for name in sorted(names)) + r")\b")


PERSONAL_COLUMNS = _personal_column_pattern(DROPPED_PERSONAL_COLUMNS)
# reviewer* is never legitimate whatever follows it -- reviewer_name, a bare
# reviewer, reviewerid -- so the family is caught rather than the two spellings
# the current snapshot happens to ship, matching the integration check's
# `LIKE 'reviewer%'`. host_* cannot be swept the same way: host_is_superhost is
# kept.
ANY_REVIEWER_COLUMN = re.compile(r"\breviewer\w*\b")


def executable_sql(sql: str) -> str:
    """`sql` with the parts that cannot create a column removed.

    Comments go, and so do single-quoted literals: the `COMMENT ON TABLE`
    statements in the first migration list the dropped columns by name, in a
    quoted string, precisely to record that they are absent. A double-quoted
    identifier is left alone -- `CREATE TABLE x ("host_name" text)` is a real
    column and has to be caught.
    """
    return _SQL_NOT_EXECUTABLE.sub(" ", sql)


def migration_sql() -> list[tuple[str, str]]:
    """Every migration, as (file name, the part that can create a column)."""
    return [
        (path.name, executable_sql(path.read_text(encoding="utf-8")))
        for path in sorted(MIGRATIONS.glob("*.sql"))
    ]


def string_literals(path: Path) -> Iterator[tuple[int, str]]:
    """Every string constant in a module, minus docstrings and the dropped list.

    An AST walk rather than a grep, for the same reason the LLM-boundary test
    walks the package: it polices every file including ones not yet written, and
    it can tell a column name in a `COPY` statement from the same name in a
    paragraph explaining why it is dropped.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    skipped: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, _HAS_DOCSTRING):
            first = node.body[0] if node.body else None
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                skipped.add(id(first.value))
        elif isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in DECLARATION_SITES
            for target in node.targets
        ):
            skipped.update(id(child) for child in ast.walk(node))

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in skipped
        ):
            yield node.lineno, node.value


def git(*args: str) -> subprocess.CompletedProcess[str]:
    """Ask git itself. The claim in `docs/DATA.md` is about git's own rules.

    Reimplementing `.gitignore` matching would be a second, worse answer to a
    question git answers exactly -- and the pattern that matters most here,
    `/runs/`, is the kind a naive matcher gets wrong.
    """
    executable = shutil.which("git")
    if executable is None:  # pragma: no cover - git is present wherever CI runs
        pytest.skip("git is not installed")
    return subprocess.run(  # noqa: S603 - fixed argv, no shell, no user input
        (executable, "-C", str(REPO_ROOT), *args),
        capture_output=True,
        text=True,
        check=False,
    )


def tracked_files(*paths: str) -> list[str]:
    """The files git tracks under `paths`, or every tracked file if none given.

    A failed `git ls-files` prints nothing on stdout, which reads exactly like
    "git tracks no corpus data" -- the same trap the agent's tools are written
    to avoid, and it would turn this audit into a test that cannot fail. So a
    non-zero exit is an error here, not an empty result.

    `-z` because a path with a space in it would otherwise split into two names
    that match nothing.
    """
    result = git("ls-files", "-z", "--", *paths)
    assert result.returncode == 0, f"git ls-files failed: {result.stderr.strip()}"
    return [name for name in result.stdout.split("\0") if name]


def require_work_tree() -> None:
    """Skip where there is no git checkout at all; fail where git cannot read one.

    An installed sdist has no `.git`, and CI checks the repository out, so the
    gitignore claims are still enforced where it matters. But a checkout git
    refuses to read -- a broken `GIT_DIR`, or the safe.directory check in a
    container -- is a failure, not an absence: skipping it would turn this whole
    class green without asking git a single question.
    """
    if not (REPO_ROOT / ".git").exists():
        pytest.skip("no .git here, so there is no checkout to interrogate")
    result = git("rev-parse", "--is-inside-work-tree")
    assert result.returncode == 0, (
        f"there is a .git but git cannot read it: {result.stderr.strip()}"
    )


class TestTheScannersCanFail:
    """A scanner that finds nothing may be broken rather than reassuring.

    These are the planted violations. If one of them stops firing, every other
    test in this module has quietly become decorative.
    """

    def test_the_sql_scan_catches_a_personal_column(self) -> None:
        planted = "CREATE TABLE listings (id int4, host_name text)"
        assert PERSONAL_COLUMNS.search(executable_sql(planted))

    def test_the_sql_scan_catches_a_quoted_identifier(self) -> None:
        """A double-quoted identifier is a column, not prose."""
        planted = 'CREATE TABLE listings (id int4, "host_name" text)'
        assert PERSONAL_COLUMNS.search(executable_sql(planted))

    def test_the_sql_scan_ignores_a_column_named_in_a_comment(self) -> None:
        planted = "-- host_name is dropped at parse time\nCREATE TABLE listings (id int4)"
        assert not PERSONAL_COLUMNS.search(executable_sql(planted))

    def test_the_sql_scan_ignores_a_column_named_in_a_quoted_string(self) -> None:
        planted = "COMMENT ON TABLE listings IS 'Carries no host_id and no host_name.'"
        assert not PERSONAL_COLUMNS.search(executable_sql(planted))

    def test_the_sql_scan_sees_a_column_after_a_comment_marker_inside_a_literal(self) -> None:
        """Migration 0002 puts ` -- ` inside a COMMENT literal; what follows is still SQL."""
        planted = (
            "COMMENT ON TABLE reviews IS 'Kept for citation -- never searched.';\n"
            "ALTER TABLE reviews ADD COLUMN reviewer_name text;\n"
            "COMMENT ON COLUMN reviews.comments IS 'Scrubbed before display.';"
        )
        assert PERSONAL_COLUMNS.search(executable_sql(planted))
        assert ANY_REVIEWER_COLUMN.search(executable_sql(planted))

    def test_the_sql_scan_sees_a_column_after_a_quote_inside_a_comment(self) -> None:
        """The other order: an apostrophe in a comment opens no literal."""
        planted = (
            "-- the host's own name is never stored\n"
            "CREATE TABLE listings (id int4, host_name text);\n"
            "COMMENT ON TABLE listings IS 'one row per listing';"
        )
        assert PERSONAL_COLUMNS.search(executable_sql(planted))

    def test_the_sql_scan_still_sees_the_columns_that_are_kept(self) -> None:
        """Stripping comments and literals must not strip the statement too."""
        initial = dict(migration_sql())["0001_initial.sql"]
        assert KEPT_HOST_COLUMN in initial
        assert "CREATE TABLE listings" in initial

    def test_the_reviewer_scan_catches_a_suffix_nobody_thought_of(self) -> None:
        assert ANY_REVIEWER_COLUMN.search("CREATE TABLE reviews (reviewer_handle text)")

    def test_the_python_scan_catches_a_planted_column(self, tmp_path: Path) -> None:
        planted = tmp_path / "leaky.py"
        planted.write_text(
            '"""A docstring may discuss host_name freely."""\n'
            'COLUMNS = ("listing_id", "host_name")\n',
            encoding="utf-8",
        )
        found = {text for _, text in string_literals(planted) if PERSONAL_COLUMNS.search(text)}
        assert found == {"host_name"}

    def test_the_python_scan_catches_a_reviewer_column_nobody_listed(self, tmp_path: Path) -> None:
        planted = tmp_path / "leaky.py"
        planted.write_text(
            'SQL = "INSERT INTO reviews (listing_id, reviewer_handle) VALUES (%s, %s)"\n',
            encoding="utf-8",
        )
        found = [text for _, text in string_literals(planted) if ANY_REVIEWER_COLUMN.search(text)]
        assert len(found) == 1

    def test_the_python_scan_skips_docstrings_and_the_dropped_list(self, tmp_path: Path) -> None:
        clean = tmp_path / "clean.py"
        clean.write_text(
            '"""host_id and reviewer_name are dropped while parsing."""\n'
            'DROPPED_PERSONAL_COLUMNS = frozenset({"host_id", "reviewer_name"})\n'
            "\n"
            "def f() -> str:\n"
            '    """Returns nothing about host_name."""\n'
            '    return "SELECT name FROM listings"\n',
            encoding="utf-8",
        )
        assert [text for _, text in string_literals(clean) if PERSONAL_COLUMNS.search(text)] == []


class TestNoPersonalColumnExistsInTheSchema:
    """The schema, asserted without a database so it is asserted on every PR.

    The integration suite checks `information_schema` once the migrations have
    been applied, which is the stronger check and the slower one. This is the
    same guarantee read off the files, and it is the one that needs no
    database.
    """

    def offenders(self, pattern: re.Pattern[str]) -> list[str]:
        return [
            f"{name}: {match.group(0)}"
            for name, body in migration_sql()
            for match in pattern.finditer(body)
        ]

    def test_the_migrations_create_no_personal_column(self) -> None:
        found = self.offenders(PERSONAL_COLUMNS)
        assert found == [], f"a personal column reached a migration: {found}"

    def test_the_migrations_create_no_reviewer_column_of_any_kind(self) -> None:
        found = self.offenders(ANY_REVIEWER_COLUMN)
        assert found == [], f"reviewer identity reached a migration: {found}"

    def test_there_are_migrations_to_scan(self) -> None:
        """Otherwise both tests above pass by scanning nothing."""
        assert migration_sql()


class TestNoPersonalColumnExistsAnywhereInTheSource:
    """Every string Scout's own code can put into a statement.

    The parse-time check in the parser tests is the load-bearing one -- a field
    that does not exist cannot be written. This is the backstop for the other
    direction: SQL that names a column the typed rows do not have. It fails at
    the first `COPY`, but only if someone runs the load, and only if they are
    watching.
    """

    def test_no_string_literal_in_the_package_names_a_personal_column(self) -> None:
        offenders = [
            f"{path.relative_to(SRC)}:{line}: {match.group(0)}"
            for path in sorted(SRC.rglob("*.py"))
            for line, text in string_literals(path)
            for pattern in (PERSONAL_COLUMNS, ANY_REVIEWER_COLUMN)
            for match in pattern.finditer(text)
        ]
        assert offenders == [], f"a personal column name reached the source: {offenders}"

    def test_there_are_modules_to_scan(self) -> None:
        """Otherwise the test above passes by walking an empty directory."""
        assert len(list(SRC.rglob("*.py"))) > 1

    def test_only_the_parsers_declare_the_dropped_list(self) -> None:
        """The scan's one blind spot, closed.

        The names in a `DROPPED_PERSONAL_COLUMNS = ...` assignment are skipped,
        because that list exists in order to spell them out. A second module
        assigning that name would get the same exemption and could hide a real
        column inside it, so there is exactly one such assignment and this says
        where.
        """
        declaring = sorted(
            str(path.relative_to(SRC))
            for path in SRC.rglob("*.py")
            if any(
                isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id in DECLARATION_SITES
                    for target in node.targets
                )
                for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            )
        )
        assert declaring == ["data/parsers.py"]


class TestTheLoaderWritesNoPersonalColumn:
    """The write path, stated as a guarantee rather than read off the text.

    The scan above covers the loader's SQL, because that SQL is string literals
    in `src/`. This is the same fact asserted through the loader's own column
    lists, so renaming a constant fails the import here instead of leaving a
    scan that quietly matches nothing.
    """

    def test_no_column_the_loader_copies_is_a_personal_one(self) -> None:
        written = frozenset(_LISTING_COLUMNS) | frozenset(_REVIEW_COLUMNS)
        assert written & DROPPED_PERSONAL_COLUMNS == frozenset()
        assert [column for column in sorted(written) if ANY_REVIEWER_COLUMN.fullmatch(column)] == []

    def test_host_is_superhost_is_written_because_it_describes_the_listing(self) -> None:
        """The deliberate exception, asserted so it is not swept up by mistake."""
        assert KEPT_HOST_COLUMN in _LISTING_COLUMNS
        assert KEPT_HOST_COLUMN not in DROPPED_PERSONAL_COLUMNS
        assert not PERSONAL_COLUMNS.fullmatch(KEPT_HOST_COLUMN)


class TestTheDocumentedListAndTheCodeAgree:
    """One source of truth, because a hand-kept copy had already drifted.

    `docs/DATA.md` section 4 is the binding list; `DROPPED_PERSONAL_COLUMNS` is
    what the code enforces. A column added to the prose and not the code is a
    promise nothing keeps, and the reverse is a dropped column nobody can
    explain.
    """

    def documented_columns(self) -> frozenset[str]:
        """The backticked names in the first column of the section-4 table.

        Only the table rows, and only their first cell: the prose around the
        table backticks other things -- `INSERT`, `host_is_superhost` -- and a
        looser pattern picks those up and compares the wrong two sets.
        """
        doc = DATA_DOC.read_text(encoding="utf-8")
        section = doc.split("## 4. Personal data: dropped at load time", 1)
        assert len(section) == 2, "docs/DATA.md section 4 has been renamed"
        after_table = section[1].split("`host_is_superhost` **is** kept", 1)
        assert len(after_table) == 2, (
            "docs/DATA.md section 4 no longer says `host_is_superhost` **is** kept, "
            "so the end of the dropped-fields table cannot be found"
        )
        table = after_table[0]

        documented: set[str] = set()
        for line in table.splitlines():
            if not line.startswith("|") or line.startswith("|--"):
                continue
            source_column = line.split("|")[1]
            documented.update(re.findall(r"`(\w+)`", source_column))
        return frozenset(documented)

    def test_the_section_four_table_names_exactly_what_the_code_drops(self) -> None:
        assert self.documented_columns() == DROPPED_PERSONAL_COLUMNS

    def test_the_table_was_actually_parsed(self) -> None:
        """A parser that finds no rows would make the comparison meaningless."""
        assert len(self.documented_columns()) > 5


def trace_dir_in_repo() -> Path | None:
    """`SCOUT_TRACE_DIR` relative to the repository, or None when it lies outside.

    Absolute is not the same as outside: `/home/me/scout/runs` is inside a
    checkout at `/home/me/scout`, and a trace there can be committed.
    """
    trace_dir = get_settings().trace_dir
    if not trace_dir.is_absolute():
        return trace_dir
    root = REPO_ROOT.resolve()
    resolved = trace_dir.resolve()
    return resolved.relative_to(root) if resolved.is_relative_to(root) else None


def names_judged_listings(path: Path) -> bool:
    """Whether a JSON file is what `scout eval label` writes: listings by Airbnb id."""
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        # Tracked but deleted on disk, or not plain JSON: neither is a label file.
        return False
    judgements = body.get("judgements") if isinstance(body, dict) else None
    return isinstance(judgements, list) and any(
        isinstance(item, dict) and "source_listing_id" in item for item in judgements
    )


class TestNoCorpusDataIsInTheRepo:
    """Hard constraint 1. Gitignored is the mechanism; untracked is the claim."""

    @pytest.fixture(autouse=True)
    def _work_tree(self) -> None:
        require_work_tree()

    def test_the_data_directories_are_ignored(self) -> None:
        for path in ("data/london/listings.csv.gz", "eval/labels/relevance.json"):
            assert git("check-ignore", "-q", path).returncode == 0, f"{path} is not ignored"

    def test_the_trace_directory_is_ignored(self) -> None:
        """A step record quotes listing and review text, so a trace stays local."""
        trace_dir = trace_dir_in_repo()
        if trace_dir is None:
            pytest.skip(f"SCOUT_TRACE_DIR is {get_settings().trace_dir}: outside the repo")
        probe = str(trace_dir / "run-0123.jsonl")
        assert git("check-ignore", "-q", probe).returncode == 0, (
            f"SCOUT_TRACE_DIR is {trace_dir}, which .gitignore does not cover"
        )

    def test_nothing_under_those_directories_is_tracked(self) -> None:
        """Ignoring a path does not untrack a file committed before the rule."""
        trace_dir = trace_dir_in_repo()
        paths = ["data", "eval/labels"]
        if trace_dir is not None:
            paths.append(str(trace_dir))
        tracked = tracked_files(*paths)
        assert tracked == [], f"corpus or trace files are tracked: {tracked}"

    def test_no_tracked_file_is_corpus_shaped(self) -> None:
        """Catches the copy committed somewhere the ignore rules do not reach."""
        offenders = [
            name for name in tracked_files() if name.lower().endswith(tuple(CORPUS_SUFFIXES))
        ]
        assert offenders == [], f"corpus-shaped files are tracked: {offenders}"

    def test_no_tracked_file_is_a_label_file(self) -> None:
        """`scout eval label` can be pointed anywhere, and its files hold Airbnb ids."""
        offenders = [
            name
            for name in tracked_files()
            if name.endswith(".json") and names_judged_listings(REPO_ROOT / name)
        ]
        assert offenders == [], f"relevance labels are tracked: {offenders}"

    def test_the_label_scan_knows_a_label_file(self, tmp_path: Path) -> None:
        planted = tmp_path / "calm.json"
        planted.write_text('{"judgements": [{"source_listing_id": 1}]}', encoding="utf-8")
        assert names_judged_listings(planted)
        for other in ('{"judgements": []}', "// not JSON", "[]"):
            planted.write_text(other, encoding="utf-8")
            assert not names_judged_listings(planted)
        assert not names_judged_listings(tmp_path / "deleted.json")

    def test_the_tracked_file_list_was_actually_read(self) -> None:
        """Otherwise the two tests above pass against an empty list."""
        assert "pyproject.toml" in tracked_files()


class TestThePrivacyAffordancesSurviveAnEdit:
    """docs/DATA.md section 6 counts these as enforcement, so they are asserted.

    Both are prose in a template nothing else reads, which is exactly the kind
    of thing a tidy-up deletes.
    """

    def test_the_pull_request_template_asks_about_personal_data(self) -> None:
        template = " ".join(PR_TEMPLATE.read_text(encoding="utf-8").split())
        assert "No personal data stored or displayed" in template
        assert "No Inside Airbnb data" in template
        # Verification output is pasted into a public PR body, so the same
        # listing-name rule as the bug report applies (docs/DATA.md section 4).
        assert "no listing names or listing ids pasted into this PR" in template
        assert "run it with `--redact`" in template
        assert "(`scout ask --redact` leaves them out)" in template

    def test_the_bug_report_template_asks_reporters_not_to_paste_names(self) -> None:
        template = " ".join(BUG_TEMPLATE.read_text(encoding="utf-8").split())
        assert "I have not pasted personal data" in template
        assert "no listing names" in template
        assert "no listing ids, Airbnb's or Scout's" in template
        assert "Before you paste Scout's output anywhere below" in template

    def test_the_bug_report_template_asks_for_redacted_output(self) -> None:
        """The note, the trace field and the log field all ask for `--redact`.

        The flag, not a command the reporter has to get right on their own
        shell, is what keeps listing names and ids out of a public issue.
        """
        template = " ".join(BUG_TEMPLATE.read_text(encoding="utf-8").split())
        assert 'uv run scout ask "..." --json --redact' in template
        assert "If I pasted `scout ask` output, I ran it with `--redact`" in template
        assert template.count("--redact") >= 4


class TestRedactionForPostingFailsClosed:
    """What `scout ask --redact` keeps is built from one allowlist (docs/DATA.md section 4).

    Listing titles are host-written and some carry the host's first name; any
    listing id leads back to the listing. Deleting the fields known today would
    pass every test and then leak the first field added tomorrow -- a tool
    call's listing id, an answer that quotes a title. So the redaction keeps only
    what is listed, at every depth, and these tests attack it with output shaped
    like the future.
    """

    def test_every_key_path_is_kept_except_the_ones_deliberately_removed(self) -> None:
        """Failing closed is safe but quiet: an unclassified key just vanishes.

        So the paths a fully populated document loses must be exactly these. A
        key added anywhere in `run_to_json` lands in the difference and fails
        here, and whoever added it decides whether it may be posted.
        """
        document = run_to_json(_hostile_run(), NO_NAMES)

        lost = _key_paths(document) - _key_paths(redact_for_posting(document))

        assert lost == {
            # The listing's host-written title, and both of its ids.
            "candidates[].name",
            "candidates[].id",
            "candidates[].source_listing_id",
            # A point, and around a listing, that listing's point. The radius
            # and whether there was a `near` at all are kept.
            "attempts[].filters.near.latitude",
            "attempts[].filters.near.longitude",
            "relaxations[].filters.near.latitude",
            "relaxations[].filters.near.longitude",
            # Words written after reading reviews, and the reviews' own.
            "answer.recommendations[].reason",
            "answer.recommendations[].quotes",
            "answer.recommendations[].quotes[].passages",
            "answer.recommendations[].quotes[].written",
            # The agent's own words, written after it has read titles.
            "explanation",
            "attempts[].semantic_query",
            "tool_calls[].arguments.semantic_query",
            "tool_calls[].arguments.near.latitude",
            "tool_calls[].arguments.near.longitude",
            # Whatever a tool names it, a listing id is not posted.
            "tool_calls[].arguments.listing_id",
        }

    def test_no_name_or_id_survives_in_the_posted_text(self) -> None:
        posted = json.dumps(redact_for_posting(run_to_json(_hostile_run(), NO_NAMES)))

        assert HOST_NAME not in posted
        assert str(AIRBNB_ID) not in posted
        assert str(SCOUT_ID) not in posted

    def test_what_a_bug_report_needs_is_kept_unchanged(self) -> None:
        document = run_to_json(_hostile_run(), NO_NAMES)

        redacted = redact_for_posting(document)

        assert redacted["redacted"] is True
        assert redacted["query"] == document["query"]
        assert redacted["mode"] == document["mode"]
        assert redacted["stop_reason"] == document["stop_reason"]
        assert redacted["unmet_filters"] == document["unmet_filters"] == ["max_price"]
        assert redacted["usage"] == document["usage"]
        assert redacted["parse"]["responses"] == document["parse"]["responses"]
        asks = document["parse"]["unsupported_constraints"]
        assert redacted["parse"]["unsupported_constraints"] == asks
        # What code wrote: the opening may quote the guest's own request, and a trade has
        # the budget and a price already given with the candidate.
        assert redacted["answer"]["opening"] == document["answer"]["opening"]
        (posted,), (item,) = (d["answer"]["recommendations"] for d in (redacted, document))
        assert posted["trade"] == item["trade"] == "If you could go £20 over your £100 a night"
        assert redacted["attempts"][0]["branches"] == document["attempts"][0]["branches"]
        assert redacted["candidates"][0]["price_gbp"] == document["candidates"][0]["price_gbp"]
        ran, refused, searched = document["tool_calls"]
        # Everything but the arguments that name a listing, and a refusal whole.
        assert redacted["tool_calls"] == [
            ran | {"arguments": {"max_price": 150, "near": {"radius_km": 1}}},
            refused,
            searched | {"arguments": {"max_price": 150}},
        ]
        (step,) = document["relaxations"]
        near = {"near": {"radius_km": 0.5}}
        assert redacted["relaxations"] == [step | {"filters": step["filters"] | near}]
        assert redacted["attempts"][0]["filters"]["near"] == {"radius_km": 0.5}
        assert redacted["parse"]["filters"]["near"] is None

    def test_fields_nobody_has_classified_yet_are_left_out(self) -> None:
        # Shaped like output that does not exist yet: an answer that is one text, a listing
        # description, a tool call's result, per-attempt result ids, a call
        # recorded in an unexpected shape, and a filter value that is not flat.
        future = run_to_json(_hostile_run(), NO_NAMES)
        future["answer"] = f"{HOST_NAME}'s cosy flat is the closest match"
        future["candidates"][0]["description"] = f"Hi, I'm {HOST_NAME}"
        future["tool_calls"][0]["result"] = {"name": f"{HOST_NAME}'s cosy flat"}
        future["tool_calls"][1]["error"]["message"] = f"{HOST_NAME}'s cosy flat is not a name"
        future["tool_calls"].append(["get_reviews", {"listing_id": AIRBNB_ID}])
        future["attempts"][0]["result_ids"] = [AIRBNB_ID]
        future["attempts"][0]["filters"]["max_price"] = {"from_listing": AIRBNB_ID}
        future["attempts"][0]["filters"]["amenities"] = [{"listing_id": AIRBNB_ID}]
        future["parse"]["responses"].append("not an object")

        redacted = redact_for_posting(future)

        posted = json.dumps(redacted, ensure_ascii=False)
        assert HOST_NAME not in posted
        assert str(AIRBNB_ID) not in posted
        assert "answer" not in redacted
        # An item of the wrong shape keeps its place as a null, so positions hold.
        assert redacted["tool_calls"][3] is None
        assert redacted["parse"]["responses"][-1] is None
        assert "max_price" not in redacted["attempts"][0]["filters"]
        # A list leaf is kept only if every item is flat.
        assert "amenities" not in redacted["attempts"][0]["filters"]

    def test_the_redacted_document_shares_nothing_with_the_original(self) -> None:
        document = run_to_json(_hostile_run(), NO_NAMES)
        before = json.dumps(document)

        redacted = redact_for_posting(document)
        redacted["parse"]["responses"].clear()
        redacted["candidates"][0]["price_gbp"] = 0

        assert json.dumps(document) == before

    def test_nothing_that_names_or_identifies_a_listing_is_ever_allowed(self) -> None:
        allowed = _allowlisted_keys(POSTABLE)
        for identifier in (
            "id",
            "source_listing_id",
            "listing_id",
            "description",
            "explanation",
            "quotes",
            "passages",
            "written",
            "latitude",
            "longitude",
        ):
            assert identifier not in allowed, identifier
        # "name" is allowed in exactly one place: which tool a call was.
        assert _paths_named(POSTABLE, "name") == {"tool_calls[].name"}
        # And "reason" in two that Parse and code write. Never the answer's.
        assert _paths_named(POSTABLE, "reason") == {
            "parse.unsupported_constraints[].reason",
            "relaxations[].reason",
        }

    def test_a_new_filter_is_not_posted_until_it_is_classified(self) -> None:
        """The filter allowlist is written out, not derived from `Filters`.

        Derived, a filter added later -- say, one naming a listing to search
        near -- would be posted in three places without anyone deciding to.
        """
        postable = POSTABLE["parse"]
        assert isinstance(postable, Mapping)
        assert set(filters_to_json(Filters(), NO_NAMES)) == set(
            postable["filters"]  # type: ignore[arg-type]
        )

    def test_every_argument_a_real_tool_takes_is_classified(self) -> None:
        """The allowlist was written before the tools existed; this ties it to them.

        Each argument is kept or deliberately withheld -- the agent's own search
        text and any listing id -- so an argument a tool gains later fails here
        until someone decides, rather than being posted or dropped by accident.
        """
        allowlist = POSTABLE["tool_calls"]
        assert isinstance(allowlist, Each)
        assert isinstance(allowlist.spec, Mapping)
        kept = set(allowlist.spec["arguments"])  # type: ignore[arg-type]
        withheld = {"semantic_query", "listing_id"}
        assert not kept & withheld
        for tool in TOOLS:
            unclassified = set(tool.input_model.model_fields) - kept - withheld
            assert not unclassified, f"{tool.name} takes {unclassified}"

    def test_every_number_a_real_tool_reports_is_classified(self) -> None:
        """As for arguments: a key a tool's summary gains later fails here first."""
        allowlist = POSTABLE["tool_calls"]
        assert isinstance(allowlist, Each)
        assert isinstance(allowlist.spec, Mapping)
        assert set(allowlist.spec["result"]) == _every_summary_key()  # type: ignore[arg-type]

    def test_a_tool_s_summary_carries_no_title_and_no_review_text(self) -> None:
        answered = every_tool_answered(title=f"{HOST_NAME}'s cosy flat", review="Quiet street.")
        recorded = repr([ToolCall.from_outcome(outcome) for outcome in answered.values()])
        shown = "".join(outcome.content() for outcome in answered.values())
        assert HOST_NAME in shown
        assert "Quiet street." in shown
        assert HOST_NAME not in recorded
        assert "Quiet street." not in recorded

    def test_what_an_agent_writes_after_reading_a_title_is_not_recorded(self) -> None:
        """The redaction keeps argument values as written, so this is what makes that safe.

        A scripted agent reads a search result, then puts that listing's title in
        a filter and its id under a key no tool has. The call is refused, and
        neither reaches the record of it, redacted or not.
        """
        title = f"{HOST_NAME}'s cosy flat"
        backend = FakeBackend(
            [
                tool_use_turn("search_listings", {"semantic_query": "cosy flat"}),
                tool_use_turn(
                    "search_listings",
                    {
                        "semantic_query": "cosy flat",
                        "neighbourhoods": [title],
                        "near_listing": AIRBNB_ID,
                    },
                ),
                tool_use_turn(
                    "search_listings", {"semantic_query": "cosy flat", "neighbourhoods": [title]}
                ),
                # The one place the agent can still say what it read.
                text_turn(f"{title} suits, and I changed nothing."),
            ]
        )
        parsed = ParseResult(
            filters=Filters(), semantic_query="cosy flat", unsupported_constraints=(), ungrounded=()
        )
        usage = UsageAccumulator()
        update = run_agent(
            "cosy flat",
            parsed,
            services=Services(
                settings=SETTINGS,
                backend=backend,
                grounding=VOCABULARY,
                retriever=FakeListings(search_candidates=[candidate(SCOUT_ID, name=title)]),
            ),
            usage=usage,
            elapsed_s=lambda: 0.0,
        )
        # The agent did read the title, and was told what was wrong with using it.
        read = [
            block.content
            for block in backend.calls[-1].messages[-1].content
            + backend.calls[1].messages[-1].content
            if isinstance(block, ToolResultBlock)
        ]
        assert len(read) == 2
        assert all(title in content for content in read)

        _, by_unknown_key, by_title = update["tool_calls"]
        for call in (by_unknown_key, by_title):
            assert call.arguments is None
            assert HOST_NAME not in repr(call)
            assert str(AIRBNB_ID) not in repr(call)
        assert by_unknown_key.error == ToolRefusal("invalid_argument", ("<unexpected argument>",))
        assert by_title.error == ToolRefusal("unknown_name", ("neighbourhoods",))

        document = run_to_json(
            RunResult(
                query="cosy flat",
                mode="agent",
                parsed=parsed,
                candidates=update["candidates"],
                attempts=tuple(update["attempts"]),
                tool_calls=tuple(update["tool_calls"]),
                relaxations=(),
                stop_reason=update["stop_reason"],
                explanation=update["explanation"],
                unmet_filters=update["unmet_filters"],
                answer=NO_ANSWER,
                answer_times=NO_TIME,
                thin_threshold=5,
                usage=usage,
                parse_ms=0.0,
                elapsed_ms=0.0,
            ),
            NO_NAMES,
        )
        assert document["explanation"] == f"{title} suits, and I changed nothing."
        assert HOST_NAME not in json.dumps(document["tool_calls"])
        assert str(AIRBNB_ID) not in json.dumps(document["tool_calls"])
        posted = json.dumps(redact_for_posting(document))
        assert HOST_NAME not in posted
        assert str(AIRBNB_ID) not in posted
        assert str(SCOUT_ID) not in posted

    def test_tool_arguments_cover_the_filter_vocabulary(self) -> None:
        # A filter the agent changed is the most useful thing in a bug report,
        # so every one is kept (a `near` filter without its point).
        filters = set(filters_to_json(Filters(), NO_NAMES))
        arguments = POSTABLE["tool_calls"]
        assert isinstance(arguments, Each)
        assert isinstance(arguments.spec, Mapping)
        assert filters <= set(arguments.spec["arguments"])  # type: ignore[arg-type]

    @pytest.mark.parametrize("mode", get_args(SearchMode))
    def test_a_redacted_trace_names_and_identifies_no_listing(self, mode: SearchMode) -> None:
        """The human trace is drawn by code, not built from the allowlist.

        So it cannot fail closed by construction. This is its tripwire: the
        run carries a tool call by listing id, a search in the agent's own words
        and an explanation that names a host, and a section of the trace that
        prints any of them without honouring `redact` fails here.
        """
        run = replace(_hostile_run(), mode=mode)
        text = render_run(run, NO_NAMES, redact=True)

        assert HOST_NAME not in text
        assert str(AIRBNB_ID) not in text
        assert str(SCOUT_ID) not in text
        assert "51.5432" not in text  # the attempt's point
        assert "51.6789" not in text  # the tool call's point
        assert "plus near (point removed) within 0.5 km" in " ".join(text.split())
        for stand_in in (REDACTED_EXPLANATION, REDACTED_REASON, REDACTED_QUOTE):
            assert text.count(stand_in) == 1
        # And everything it withheld is in the run that is not redacted: the title in the
        # answer and the results, the reason, the guest's words, the explanation, and the
        # search text both in its step and in the line on searches.
        assert text.count(REDACTED_NAME) == text.count(REDACTED_SEARCH) == 2
        assert " ".join(render_run(run, NO_NAMES).split()).count(HOST_NAME) == 7


HOST_NAME = "Sarah"
#: Both are looked for in output that also holds timings, so both have more digits
#: than any timing can print. A float shows at most 17, and a short id would turn up
#: in one by chance every few hundred runs.
AIRBNB_ID = 9876543210987654321
SCOUT_ID = 1234567891234567891
NO_NAMES = LookupNames(by_field={})


def _key_paths(node: object, prefix: str = "") -> set[str]:
    """Every key path in a JSON document, list positions collapsed to `[]`."""
    paths: set[str] = set()
    if isinstance(node, Mapping):
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            paths |= {path} | _key_paths(value, path)
    elif isinstance(node, list):
        for item in node:
            paths |= _key_paths(item, f"{prefix}[]")
    return paths


def _allowlisted_keys(spec: object) -> set[str]:
    if isinstance(spec, Each):
        return _allowlisted_keys(spec.spec)
    if isinstance(spec, Mapping):
        keys = set(spec)
        for value in spec.values():
            keys |= _allowlisted_keys(value)
        return keys
    return set()


def _paths_named(spec: object, name: str, prefix: str = "") -> set[str]:
    if isinstance(spec, Each):
        return _paths_named(spec.spec, name, f"{prefix}[]")
    found: set[str] = set()
    if isinstance(spec, Mapping):
        for key, value in spec.items():
            path = f"{prefix}.{key}" if prefix else key
            if key == name:
                found.add(path)
            found |= _paths_named(value, name, path)
    return found


def _every_summary_key() -> set[str]:
    """Every key any tool's result summary has."""
    return {
        key
        for outcome in every_tool_answered().values()
        if outcome.result is not None
        for key in outcome.result.summary()
    }


def _hostile_run() -> RunResult:
    """A fully populated run: a title naming its host, ids, an attempt, a tool call by id."""
    listing = Candidate(
        id=SCOUT_ID,
        source_listing_id=AIRBNB_ID,
        name=f"\U0001f3e0 {HOST_NAME}'s cosy flat by \u0141\u00f3d\u017a park",
        distance=0.5,
        neighbourhood="Hackney",
        room_type="Entire home/apt",
        property_type="Entire rental unit",
        latitude=51.5,
        longitude=-0.1,
        price_gbp=120.0,
        accommodates=2,
        bedrooms=1,
        beds=1,
        bathrooms=1.0,
        minimum_nights=1,
        rating=4.8,
        location_score=4.9,
        number_of_reviews=12,
        instant_bookable=None,
        host_is_superhost=False,
    )
    filters = Filters(neighbourhood_ids=(7,), max_price=150)
    around_the_listing = filters.model_copy(
        update={"near": NearFilter(latitude=51.54321, longitude=-0.0612, radius_km=0.5)}
    )
    parsed = ParseResult(
        filters=filters,
        semantic_query="cosy flat",
        unsupported_constraints=(UnsupportedConstraint(constraint="wifi", reason="no filter"),),
        ungrounded=(UngroundedValue("amenities", "Wifi"),),
        attempts=(ParseAttempt(raw_output='{"max_price": 150}'),),
    )
    attempt = Attempt(
        filters=around_the_listing,
        semantic_query=f"more like {HOST_NAME}'s cosy flat",
        limit=100,
        ef_search=100,
        branches=(BranchRun(MappingProxyType({"neighbourhood_ids": 7}), 1, 3.0),),
        requested_branches=1,
        fanout_capped=False,
        post_filter_columns=(),
        null_excluding_columns=("price_gbp",),
        index_rows=1,
        exact=False,
        rows=1,
        cold=False,
        embed_ms=1.0,
        latency_ms=5.0,
    )
    # Every argument at once, and every number a result can carry, though no one
    # tool takes or returns them all.
    lookup = ToolCall(
        name="get_listing",
        arguments={
            "listing_id": AIRBNB_ID,
            "max_price": 150,
            "semantic_query": f"near {HOST_NAME}'s flat",
            "near": {"latitude": 51.6789, "longitude": -0.2345, "radius_km": 1},
        },
        result=dict.fromkeys(sorted(_every_summary_key()), 3),
        error=None,
        latency_ms=2.0,
        repeated=False,
        turn=1,
    )
    refused = ToolCall(
        name="search_listings",
        arguments=None,
        result=None,
        error=ToolRefusal(code="unknown_name", fields=("neighbourhoods",)),
        latency_ms=0.1,
        repeated=False,
        turn=2,
    )
    # The call behind the attempt, which is where the trace shows what was searched.
    searched = ToolCall(
        name="search_listings",
        arguments={"max_price": 150, "semantic_query": attempt.semantic_query},
        result={"returned": 1, "limit": 100},
        error=None,
        latency_ms=6.0,
        repeated=False,
        turn=3,
    )
    step = AppliedRelaxation(
        relaxation=MoveBound(field="max_price"),
        filters=around_the_listing,
        matches_before=0,
        matches_after=1,
        reason="raised max_price from £100 to £150 (matching listings: 0 before, 1 after)",
    )
    usage = UsageAccumulator()
    usage.record_usage("parse", "claude-haiku-4-5", Usage(input_tokens=10, output_tokens=5))
    return RunResult(
        query="cosy flat",
        mode="agent",
        parsed=parsed,
        candidates=(listing,),
        attempts=(attempt,),
        tool_calls=(lookup, refused, searched),
        relaxations=(step,),
        stop_reason="finished",
        explanation=f"{HOST_NAME}'s cosy flat is the best of them.",
        unmet_filters=("max_price",),
        answer=Answer(
            opening=("I can't check \u201cfree in June\u201d.",),
            recommendations=(
                Recommendation(
                    listing=RankedListing(candidate=listing, missed=("max_price",)),
                    trade="If you could go £20 over your £100 a night",
                    price="£120 a night",
                    listed=("Elevator",),
                    not_listed=("Crib",),
                    reason=f"One guest called {HOST_NAME} kind.",
                    quotes=(GuestQuote((f"{HOST_NAME} was kind.",), date(2026, 5, 1)),),
                    facts=("Sleeps 2 guests.",),
                    dropped=None,
                    has_reviews=True,
                ),
            ),
            dropped=("price",),
            evidence_dropped=("not_found",),
        ),
        answer_times=AnswerTimes(rank_ms=15.0, reviews_ms=11.0, write_ms=4200.0),
        thin_threshold=5,
        usage=usage,
        parse_ms=0.0,
        elapsed_ms=0.0,
    )


class RecordingClient:
    """Stands where the LangSmith client would, and keeps what it was asked to upload."""

    def __init__(self) -> None:
        self.uploaded: list[dict[str, Any]] = []

    def create_run(self, **run: Any) -> None:
        self.uploaded.append(run)

    def update_run(self, **run: Any) -> None:
        self.uploaded.append(run)


#: Every way the environment has of asking for uploads. The last is retired, and
#: makes LangChain refuse to run when tracing is off some other way.
TRACING_SWITCHES = (
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_V2",
    "LANGCHAIN_TRACING_V2",
    "LANGCHAIN_TRACING",
)


class TestNothingIsUploadedByTheGraphLibrary:
    """LangGraph uploads a run's whole state to LangSmith if the environment says to.

    That is unscrubbed: titles, ids, coordinates, and the agent's own words. Scout
    turns it off around every run (docs/DATA.md section 5).
    """

    @pytest.fixture(params=TRACING_SWITCHES)
    def client(
        self, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
    ) -> Iterator[RecordingClient]:
        """The environment of somebody who traces another project, and a client that records."""
        for switch in TRACING_SWITCHES:
            monkeypatch.delenv(switch, raising=False)
        monkeypatch.setenv(request.param, "true")
        monkeypatch.setenv("LANGSMITH_API_KEY", "not-a-real-key")
        client = RecordingClient()
        monkeypatch.setattr(langchain_tracer, "get_client", lambda: client)
        # LangSmith reads each variable once a process and remembers it.
        langsmith_utils.get_env_var.cache_clear()
        yield client
        langsmith_utils.get_env_var.cache_clear()

    @staticmethod
    def _services(mode: SearchMode) -> Services:
        title = f"{HOST_NAME}'s cosy flat"
        turns = [json_turn({"semantic_query": "cosy flat", "unsupported_constraints": []})]
        if mode == "agent":
            turns += [
                tool_use_turn("search_listings", {"semantic_query": "cosy flat"}),
                text_turn(f"{title} suits."),
            ]
        turns.append(answer_turn())
        return Services(
            settings=SETTINGS.model_copy(update={"mode": mode}),
            backend=FakeBackend(turns),
            grounding=VOCABULARY,
            retriever=FakeListings(search_candidates=[candidate(SCOUT_ID, name=title)] * 5),
        )

    @pytest.mark.parametrize("mode", get_args(SearchMode))
    def test_a_run_uploads_nothing_whatever_the_environment_says(
        self, client: RecordingClient, mode: SearchMode
    ) -> None:
        result = run_query("a cosy flat", self._services(mode))

        assert result.stop_reason == "finished"
        assert HOST_NAME in repr(result.candidates)
        assert client.uploaded == []

    def test_the_client_would_have_been_sent_the_listings(self, client: RecordingClient) -> None:
        """The same graph without the guard. Otherwise the test above proves nothing."""
        context = RunContext(services=self._services("agent"), usage=UsageAccumulator())

        build_graph("agent").invoke({"query": "a cosy flat"}, context=context)

        uploaded = repr(client.uploaded)
        assert f"{HOST_NAME}'s cosy flat suits." in uploaded, "the agent's closing words"
        assert str(SCOUT_ID) in uploaded, "a listing's id"
        assert "latitude" in uploaded

    def test_a_retired_handler_variable_does_not_stop_a_run(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """LangChain refuses to run with it set, so the guard removes it."""
        monkeypatch.setenv("LANGCHAIN_HANDLER", "langchain")

        assert run_query("a cosy flat", self._services("agent")).stop_reason == "finished"

    def test_two_runs_may_remove_a_retired_variable_at_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class AnotherRunGotThereFirst(UserDict[str, str]):
            def __delitem__(self, key: str) -> None:
                raise KeyError(key)

        environment = AnotherRunGotThereFirst({"LANGCHAIN_TRACING": "true"})
        monkeypatch.setattr(build, "os", SimpleNamespace(environ=environment))

        assert run_query("a cosy flat", self._services("agent")).stop_reason == "finished"

    def test_every_graph_run_goes_through_the_one_function_with_the_guard(self) -> None:
        callers = sorted(
            f"{path.relative_to(SRC)}:{function}"
            for path in SRC.rglob("*.py")
            if path.parent.name != "data"  # A database cursor streams rows there.
            for method in ("invoke", "ainvoke", "stream", "astream")
            for function in _callers_of(method, ast.parse(path.read_text(encoding="utf-8")))
        )
        assert callers == ["graph/build.py:run_query"]


class TestReviewTextIsScrubbedBeforeItIsEmbedded:
    """The scrubber half of the audit: names come out before the embedding sees them.

    `docs/DATA.md` section 4 sets two rules -- names are removed before
    embedding, not only before display, and there is one scrubber with one call
    path. The scrubber's own accuracy is `tests/unit/test_scrubber.py`; this is
    the audit that the rules hold at all.
    """

    def test_a_name_in_a_review_never_reaches_the_embedded_document(self) -> None:
        listing = ListingText(
            name="Canalside studio",
            description="Quiet, by the water.",
            neighbourhood="Hackney",
            room_type="Entire home/apt",
            property_type="Entire rental unit",
            amenities=(),
        )
        reviews = (
            ReviewText(date=date(2025, 6, 1), comments="Marisol was a wonderful host."),
            ReviewText(date=date(2025, 5, 1), comments="Thanks Marisol, see you soon!"),
        )
        document = build_doc_text(listing, reviews)
        assert "Marisol" not in document
        assert document.count(NAME_PLACEHOLDER) == 2

    def test_there_is_exactly_one_scrubber(self) -> None:
        """A second one is a second set of rules, and the display path would pick one.

        Every function in the package whose name says it scrubs is listed, so a
        helper written beside the Answer node instead of importing this one
        fails here rather than quietly drifting from the measured version.
        """
        scrubbers = sorted(
            f"{path.relative_to(SRC)}:{node.name}"
            for path in SRC.rglob("*.py")
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
            and "scrub" in node.name.lower()
        )
        assert scrubbers == ["data/document.py:scrub_personal_names"]


def _callers_of(name: str, module: ast.Module) -> list[str]:
    """The innermost function (or ``<module>``) holding each call to ``name``.

    However it is spelled -- ``name(...)`` or ``module.name(...)`` -- and in a
    sync or async function, or at module level.
    """
    callers: list[str] = []

    def visit(node: ast.AST, inside: str) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            inside = node.name
        if isinstance(node, ast.Call):
            called = node.func
            spelled = (
                called.id
                if isinstance(called, ast.Name)
                else called.attr
                if isinstance(called, ast.Attribute)
                else None
            )
            if spelled == name:
                callers.append(inside)
        for child in ast.iter_child_nodes(node):
            visit(child, inside)

    visit(module, "<module>")
    return callers


class TestReviewTextIsScrubbedBeforeItIsShown:
    """The display half: review text reaching the agent goes through the same scrubber.

    `get_reviews` is the first path that shows review text to anyone. It must
    scrub as the embedding path does, through the one function both share, so
    the measured error rates hold for what is shown as well as what is embedded.
    """

    def test_a_name_in_a_stored_review_never_reaches_a_tool_result(self) -> None:
        listings = FakeListings(
            reads=[
                [(2,)],
                [
                    (date(2025, 6, 1), "Marisol was a wonderful host.<br/>Quiet street."),
                    (date(2025, 5, 1), "Thanks Marisol, see you soon!"),
                ],
            ]
        )
        outcome = call_tool("get_reviews", {"listing_id": 7}, context(listings))
        shown = outcome.content()
        assert "Marisol" not in shown
        assert shown.count(NAME_PLACEHOLDER) == 2

    def test_a_name_in_a_stored_review_never_reaches_what_an_answer_may_quote(self) -> None:
        source = FakeListings(
            reads=[[(1,)], [(date(2025, 6, 1), "Marisol was a wonderful host.<br/>Quiet street.")]]
        )
        listing = RankedListing(candidate=candidate(7), missed=())
        ((review,),) = (item.reviews for item in fetch_evidence([listing], source=source))
        assert "Marisol" not in review.text
        assert NAME_PLACEHOLDER in review.text
        assert "Quiet street" in review.text

    def test_only_the_shared_display_function_calls_the_scrubber(self) -> None:
        """One call path: the template and the tools both go through
        `review_display_text`, which scrubs before stripping markup. A module
        calling the scrubber itself could do it in the other order."""
        callers = sorted(
            f"{path.relative_to(SRC)}:{function}"
            for path in SRC.rglob("*.py")
            for function in _callers_of(
                "scrub_personal_names", ast.parse(path.read_text(encoding="utf-8"))
            )
        )
        assert callers == ["data/document.py:review_display_text"]

    def test_no_other_module_so_much_as_names_the_scrubber(self) -> None:
        """Which also rules out passing it to `map`, or calling it by an alias."""
        for path in SRC.rglob("*.py"):
            if path == SRC / "data" / "document.py":
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                named = (
                    getattr(node, "id", None),
                    getattr(node, "attr", None),
                    getattr(node, "name", None),
                )
                assert "scrub_personal_names" not in named, path

    @pytest.mark.parametrize(
        ("planted", "caller"),
        [
            ("def show(t):\n    return scrub_personal_names(t)\n", "show"),
            ("def show(t):\n    return document.scrub_personal_names(t)\n", "show"),
            ("async def show(t):\n    return scrub_personal_names(t)\n", "show"),
            ("SHOWN = [scrub_personal_names(t) for t in TEXTS]\n", "<module>"),
        ],
    )
    def test_the_caller_scan_sees_every_way_of_calling_it(self, planted: str, caller: str) -> None:
        """A scan that missed one spelling would pass with a second call path."""
        assert _callers_of("scrub_personal_names", ast.parse(planted)) == [caller]
