#!/bin/bash
# Legacy installer regression helper; the v5 offline setup does not source it.
prepare_proot() {
    local tools_dir="${1:?project tools directory}"
    if command -v proot >/dev/null; then
        proot --version
        return
    fi
    if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
        echo 'The portable PRoot build tool requires Linux x86_64. Run setup on Cloud Bursting.' >&2
        return 1
    fi
    local url=https://github.com/proot-me/proot/releases/download/v5.5.0/proot
    local expected=db185300a9daabbce86aca7632d8c7fdc4249f6f153171954013b70c5f491ec0
    local executable="$tools_dir/proot" partial actual
    mkdir -p -- "$tools_dir"
    if [[ ! -f "$executable" ]]; then
        partial="$(mktemp "$tools_dir/.proot-download.XXXXXX")"
        echo 'Downloading official PRoot 5.5.0 (about 1.8 MB) into project scratch.'
        if command -v curl >/dev/null; then
            if ! curl --fail --location --retry 2 --connect-timeout 20 --max-time 180 --output "$partial" "$url"; then
                rm -f -- "$partial"
                return 1
            fi
        else
            echo 'curl is required to download PRoot. Load the site curl tool or supply proot on PATH.' >&2
            rm -f -- "$partial"
            return 1
        fi
    else
        partial="$executable"
    fi
    # sha256sum is part of coreutils on the target Linux system.
    actual="$(sha256sum "$partial")"
    actual="${actual%% *}"
    if [[ "$actual" != "$expected" ]]; then
        echo "PRoot checksum mismatch; refusing to execute $partial" >&2
        [[ "$partial" == "$executable" ]] || rm -f -- "$partial"
        return 1
    fi
    chmod 700 "$partial"
    if [[ "$partial" != "$executable" ]]; then
        mv -- "$partial" "$executable"
    fi
    export PATH="$tools_dir:$PATH"
    proot --version
}
