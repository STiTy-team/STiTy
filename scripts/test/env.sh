cd "$(dirname "${BASH_SOURCE[0]}")/../.."

make_env() {
  env_dir=$(mktemp -d)
  trap 'rm -rf "$env_dir"' EXIT
  uv export --quiet --frozen --project server --no-hashes --no-emit-local --all-groups -o "$env_dir/versions.txt"
  uv venv --quiet --python 3.12 "$env_dir/venv"
  uv pip install --quiet --python "$env_dir/venv/bin/python" --torch-backend cpu -c "$env_dir/versions.txt" "$@"
  PATH=$env_dir/venv/bin:$PATH
}
