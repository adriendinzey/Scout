#!/usr/bin/env bash
#
# Keeps a copy of the database's volume to go back to, and puts it back.
#
# For a change that cannot be undone from inside the database, such as moving it to another
# version of an extension. The copy is a volume of its own, named after the first with
# `_before` at the end, and holds the data directory as it is on disk. So it belongs to the
# image that wrote it, which has to be kept as well.
#
# Usage:
#   scripts/db_copy.sh keep       stop the server, copy its volume, and check the copy
#   scripts/db_copy.sh restore    stop the server, and put the copy in the volume's place
#
# A copy counts only once it has been compared with the original, byte for byte. Its seal is
# written then: a checksum of everything in it, inside the copy's own volume. `restore`
# works that checksum out again before it touches anything, so it refuses a copy that was
# interrupted or has changed. And it wipes the volume only once the copy lies in it whole.
# Interrupted at any point, either can be run again.

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
compose() { "$here/scripts/db.sh" "$@"; }

die() {
  echo "$*" >&2
  exit 1
}

# With --init, so that an interrupt ends the container and not only the client watching it.
in_volumes() { docker run --rm --init --memory 1g "$@"; }
IMAGE=alpine:3.20
# Contents, names, owners and modes, in the order the directory keeps them.
SEAL='tar -cf - -C /copy/data . | sha256sum | cut -d" " -f1'

nobody_else_uses() {
  local users
  users="$(docker ps --filter "volume=$1" --format '{{.Names}}')"
  [[ -z "$users" ]] || die "$1 is in use by $users. Wait for it to end, or stop it"
}

# Whether the copy is whole. Not being able to tell ends the script, because "it is not"
# would be a reason to remove what may be the only good copy.
is_sealed() {
  local answer=0
  in_volumes -v "$copy:/copy:ro" "$IMAGE" sh -euo pipefail -c "
    test -s /copy/seal || exit 9
    now=\$($SEAL)
    test \"\$now\" = \"\$(cat /copy/seal)\" || exit 9" || answer=$?
  case "$answer" in
    0) return 0 ;;
    9) return 1 ;;
    *) die "could not check $copy, which says nothing about it. Nothing was touched" ;;
  esac
}

volume="$(compose config | sed -n '/^volumes:/,$ s/^    name: //p')"
[[ "$volume" =~ ^[a-zA-Z0-9._-]+$ ]] || die "could not tell the database's volume from the Compose file"
copy="${volume}_before"
docker volume inspect "$volume" >/dev/null 2>&1 || die "there is no volume $volume"

case "${1:-}" in
  keep)
    # Before anything is said about a copy: it may be the only whole database there is.
    in_volumes -v "$volume:/from:ro" "$IMAGE" test ! -e /from/.restoring ||
      die "a restore into $volume was not finished, or it could not be looked at. Keep $copy, and run: scripts/db_copy.sh restore"
    if docker volume inspect "$copy" >/dev/null 2>&1; then
      nobody_else_uses "$copy"
      is_sealed && die "there is a whole copy already. If it is not wanted: docker volume rm $copy"
      die "the copy there is was not finished, or has changed. Remove it and run this again: docker volume rm $copy"
    fi
    compose stop -t 120 db
    nobody_else_uses "$volume"
    # A server that was killed leaves its postmaster.pid.
    in_volumes -v "$volume:/from:ro" "$IMAGE" test ! -e /from/postmaster.pid ||
      die "the server did not close its files, so nothing was copied. Start it, and run this again"
    docker volume create "$copy" >/dev/null
    in_volumes -v "$volume:/from:ro" -v "$copy:/copy" "$IMAGE" sh -euo pipefail -c "
      cp -a /from /copy/data
      diff -r /from /copy/data
      sync
      $SEAL > /copy/seal.part
      sync
      mv /copy/seal.part /copy/seal" || die "no copy was kept. Remove what there is: docker volume rm $copy"
    echo "$volume is copied to $copy, compared, and sealed"
    ;;
  restore)
    docker volume inspect "$copy" >/dev/null 2>&1 || die "there is no copy: no volume $copy"
    nobody_else_uses "$copy"
    is_sealed || die "$copy is not a whole copy, so nothing was touched"
    compose stop -t 120 db
    nobody_else_uses "$volume"
    in_volumes -v "$copy:/copy:ro" -v "$volume:/to" "$IMAGE" sh -euo pipefail -c '
      rm -rf /to/.restoring
      cp -a /copy/data /to/.restoring
      diff -r /copy/data /to/.restoring
      sync
      find /to -mindepth 1 -maxdepth 1 ! -name .restoring -exec rm -rf {} +
      find /to/.restoring -mindepth 1 -maxdepth 1 -exec mv {} /to/ \;
      rmdir /to/.restoring
      diff -r /copy/data /to' || die "$volume is not whole. The copy is untouched: run this again"
    echo "$copy is in the place of $volume again, compared"
    ;;
  *)
    die "usage: scripts/db_copy.sh keep|restore"
    ;;
esac
