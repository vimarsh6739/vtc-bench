"""CPU-only image for an on-demand GitHub Actions job."""

import modal

HOME = "/home/runner"
DIRECTORY = HOME + "/actions"
RUNNER_VERSION = "2.338.2"
RUNNER_SHA256 = "baebf204307bac6193480852732f0aba2ae97b6c5597c244f4d5558390147c40"


def image():
    url = (
        f"https://github.com/actions/runner/releases/download/v{RUNNER_VERSION}/"
        f"actions-runner-linux-x64-{RUNNER_VERSION}.tar.gz"
    )
    return (
        modal.Image.from_registry("ubuntu:24.04", add_python="3.13")
        .apt_install(
            "ca-certificates",
            "curl",
            "git",
            "openssh-client",
            "libicu74",
            "libkrb5-3",
            "libssl3t64",
            "liblttng-ust1t64",
            "zlib1g",
            "tar",
            "gzip",
            "jq",
            "unzip",
        )
        .run_commands(
            "useradd -m -s /bin/bash runner && mkdir /home/runner/actions",
            f"curl -fsSL --retry 3 {url} -o /tmp/agent.tar.gz",
            f"echo '{RUNNER_SHA256}  /tmp/agent.tar.gz' | sha256sum --check",
            "tar -xzf /tmp/agent.tar.gz -C /home/runner/actions && rm /tmp/agent.tar.gz && chown -R runner:runner /home/runner/actions",
            "cd /home/runner/actions && ./bin/Runner.Listener --version && externals/node24/bin/node --version && chown -R runner:runner _diag",
        )
        .apt_install("gh", "python3", "python3-venv", "libatomic1")
        .run_commands(
            "python3 -m venv /opt/browser",
            "/opt/browser/bin/python -m pip install playwright==1.66.1",
            "PLAYWRIGHT_BROWSERS_PATH=/opt/playwright /opt/browser/bin/python -m playwright install --with-deps --only-shell chromium",
            "chmod -R a+rX /opt/playwright",
        )
    )


def environment():
    # Pass an explicit environment. No Modal secrets go to the runner process.
    return {
        "HOME": HOME,
        "USER": "runner",
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "DOTNET_SYSTEM_GLOBALIZATION_INVARIANT": "1",
        "PLAYWRIGHT_BROWSERS_PATH": "/opt/playwright",
    }
