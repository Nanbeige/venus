from venus.sandbox.system_packages import APT_LOCK_WAIT_SECONDS, system_package_install_command


def test_system_package_command_skips_installed_debian_packages() -> None:
    command = system_package_install_command(
        debian=("bash", "ca-certificates", "curl", "git", "xz-utils"),
        alpine=("bash", "ca-certificates", "curl", "git", "xz"),
        rhel=("bash", "ca-certificates", "curl", "git", "xz"),
    )

    assert "dpkg-query -W" in command
    assert 'if [ "$all_installed" -eq 1 ]; then exit 0; fi' in command


def test_system_package_command_waits_for_apt_and_uses_lock_timeout() -> None:
    command = system_package_install_command(debian=("curl",), alpine=("curl",), rhel=("curl",))

    assert APT_LOCK_WAIT_SECONDS == 600
    assert 'while [ "$waited" -lt 600 ]' in command
    assert "apt|apt-get|dpkg|dpkg-preconfigu|unattended-upgr" in command
    assert "DPkg::Lock::Timeout=600" in command
    # Exhausting the probe must not abort provisioning: apt itself waits on the real
    # lock, and aborting here reported a slow sandbox as a hard install failure.
    assert "still busy after 600s" in command
    assert "remained busy after 600s' >&2; exit 1" not in command
