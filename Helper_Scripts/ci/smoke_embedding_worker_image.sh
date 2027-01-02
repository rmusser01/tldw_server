#!/usr/bin/env bash
# Exercise the built image and the mounts/commands of each embedding worker without a Redis or GPU dependency.
set -euo pipefail

image=${1:?pass the built worker image}
export SINGLE_USER_API_KEY
SINGLE_USER_API_KEY=$(openssl rand -hex 32)
run=(docker run --rm --pull=never --network none --cap-drop ALL --security-opt no-new-privileges
     -e SINGLE_USER_API_KEY -e AUTO_DOWNLOAD_MODELS=false)
# The start script changes to the API's user and keeps root's write access; Docker grants these three by default.
switch=(--cap-add SETUID --cap-add SETGID --cap-add DAC_OVERRIDE)
probe='for dir in /app/Config_Files /app/tldw_Server_API/Config_Files; do
    test -s "$dir/config.txt" && test -s "$dir/.env.example" || exit 1
done
exec "$@" --help'

run_probe() {
    local argument
    local -a command=(sh)  # $0 for the inner shell
    while IFS= read -r argument; do
        command+=("$argument")
    done
    (( ${#command[@]} > 1 ))
    "${run[@]}" "$@" "$image" sh -ec "$probe" "${command[@]}"
}
# Check the packaged defaults before host binds can mask a missing image input.
run_probe < <(docker image inspect "$image" | jq -r '.[0].Config.Cmd[]')

# Use the deployment's commands, start script and mounts, the API's data mounts included. Only bind the checkout paths
# expected for this smoke, read-only on the runner, and map the shared data volume names to disposable Docker volumes.
config=$(docker compose -f Dockerfiles/docker-compose.yml -f Dockerfiles/docker-compose.embeddings.yml \
    config --format json)
app_data=$(docker volume create)
chroma_data=""
trap 'docker volume rm "$app_data" ${chroma_data:+"$chroma_data"} >/dev/null' EXIT
chroma_data=$(docker volume create)
# The start script reads what an initialized API, user 10001 of Dockerfile.prod, leaves in its volume.
# shellcheck disable=SC2016
"${run[@]}" --cap-add CHOWN --mount "type=volume,source=$app_data,target=/app/Databases" "$image" sh -ec '
    printf "AUTH_MODE=single_user\nSINGLE_USER_API_KEY=%s\n" "$SINGLE_USER_API_KEY" >/app/Databases/.single-user.env
    echo single_user >/app/Databases/.auth_mode
    chmod 600 /app/Databases/.single-user.env
    chown -R 10001:10001 /app/Databases'
for stage in chunking embedding storage content; do
    service=$(jq -e --arg name "$stage-workers" '.services[$name] | select(.volumes_from == ["app"])' <<<"$config")
    mounts=()
    while IFS=$'\t' read -r kind source target; do
        case "$kind:$source:$target" in
            volume:app-data:/app/Databases) mounts+=(--mount "type=volume,source=$app_data,target=$target") ;;
            volume:chroma-data:/app/Databases/user_databases) mounts+=(--mount "type=volume,source=$chroma_data,target=$target") ;;
            "bind:$PWD/tldw_Server_API:/app/tldw_Server_API"|"bind:$PWD/tldw_Server_API/Config_Files:/app/Config_Files"|"bind:$PWD/Dockerfiles/entrypoints:/app/entrypoints"|"bind:$PWD/models:/app/models")
                [[ -d "$source" && "$(realpath "$source")" == "$source" ]]
                mounts+=(--mount "type=bind,source=$source,target=$target,readonly")
                ;;
            *) echo "Unexpected $stage worker mount: $kind $source -> $target" >&2; exit 1 ;;
        esac
    done < <(jq -r --argjson app "$(jq '.services.app.volumes' <<<"$config")" \
        '($app + .volumes)[] | [.type, .source, .target] | @tsv' <<<"$service")
    run_probe "${switch[@]}" "${mounts[@]}" < <(jq -r '(.entrypoint + .command)[]' <<<"$service")
done
# What a worker creates must belong to the API's user. The mounts are those of the last stage.
# shellcheck disable=SC2016
"${run[@]}" "${switch[@]}" "${mounts[@]}" "$image" sh /app/entrypoints/embeddings-worker.sh sh -ec '
    touch /app/Databases/smoke-owner
    test "$(stat -c %u /app/Databases/smoke-owner)" = 10001'
