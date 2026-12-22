# Run once inside the private E2B evaluator. Both releases use the same desktop bridge.
set -euo pipefail
checkout() {
    local dir=$1 repo=$2 commit=$3
    shift 3
    git init -q "$dir"
    git -C "$dir" remote add origin "https://github.com/$repo.git"
    git -C "$dir" sparse-checkout set --no-cone "$@"
    git -C "$dir" fetch -q --depth=1 --filter=blob:none origin "$commit"
    git -C "$dir" checkout -q --detach "$commit"
}

pip -q install --target tools uv==0.13.16
export PATH="$PWD/tools/bin:$PATH" UV_HTTP_TIMEOUT=180
checkout relay mattteufel-e2b/osworld-v2-e2b d86f8fee669efab362554e6e1bd0e1262e76baaf \
    /provider/ /runner/requirements-e2b.txt /e2b_policy.py
# Send uploads through the authenticated guest HTTP route like other requests.
# The provider's direct upload shortcut needs management credentials.
sed -i 's@return await _direct_setup_upload(request, guest, config)@pass@' relay/provider/bridge.py

checkout osworld "$1" "$2" /desktop_env/ /pyproject.toml /uv.lock /README.md /packages/ /task_loader.py \
    /evaluation_examples/task_class/generated_task_utils.py
cd osworld
# Both pinned constructors validate the provider before the first reset.
sed -i 's/"docker", "aws"/"e2b", "docker", "aws"/' desktop_env/desktop_env.py
# Use the template's ffmpeg and ffprobe, keeping the locked imageio-ffmpeg package.
skip=(--no-install-package osworld-ffmpeg)
if [[ "$1" == xlang-ai/OSWorld ]]; then
    # Use the CPU builds of the locked PyTorch versions on E2B.
    skip=(--no-install-package agp-client)
    while read -r pkg; do
        skip+=(--no-install-package "$pkg")
    done < <(awk -F'"' '/^name = "(torch|torchvision|triton|nvidia-.*)"/ {print $2}' uv.lock)
fi
uv sync --python 3.12 --frozen --no-install-project "${skip[@]}"
if [[ "$1" == xlang-ai/OSWorld ]]; then
    uv pip install --torch-backend cpu torch==2.5.1 torchvision==0.20.1
fi
uv pip install -r ../relay/runner/requirements-e2b.txt
DISPLAY=:0 .venv/bin/python -c 'from desktop_env.desktop_env import DesktopEnv'
