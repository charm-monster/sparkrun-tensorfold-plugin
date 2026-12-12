"""An artifact every rank builds together is built with each rank's own host's network settings.

The engine's build runs on every rank at once and reaches its peers over the fabric, so a rank that
took another host's devices or interface would build against a port its own machine does not have.
No container runs here: the commands each host is asked to run are read back.
"""

from __future__ import annotations

import base64
import shlex
from pathlib import Path

import pytest

from sparkrun_tensorfold_plugin.artifacts.build import Gap, Launch, _build_together
from sparkrun_tensorfold_plugin.profiles.model import CoordinatedPlan
from tests.helpers import HOSTS, Result, block_in


def script_of(command: str) -> str:
    """The script a ``docker run`` command carries: the command's last word is a shell line that
    decodes it and hands it to bash."""
    words = shlex.split(shlex.split(command)[-1])
    assert words[0] == "echo" and words[2:] == ["|", "base64", "-d", "|", "bash"]
    return base64.b64decode(words[1]).decode()


class Stop(Exception):
    """The build started its jobs and began to wait for them: all this test needs."""


def test_every_rank_of_a_joint_build_takes_the_network_settings_of_its_own_host(
    tmp_path: Path,
) -> None:
    block, model = block_in(tmp_path, "hello-engine")
    profile = block.profile
    artifact = next(a for a in profile.artifacts if isinstance(a.plan, CoordinatedPlan))
    assert isinstance(artifact.plan, CoordinatedPlan)
    started: dict[str, str] = {}

    def run(host: str, command: str) -> Result:
        if "docker run" in command:
            started[host] = command
        elif "docker inspect" in command:
            raise Stop
        return Result(0, "", "")

    hosts = list(HOSTS)
    launch = Launch(run, hosts, profile, block, model, "192.0.2.1", 0.0, 60)
    gaps = [Gap(artifact.name, host, rank, "missing") for rank, host in enumerate(hosts)]

    with pytest.raises(Stop):
        _build_together(launch, artifact, artifact.plan, gaps)

    assert sorted(started) == sorted(hosts)
    first, second = script_of(started[hosts[0]]), script_of(started[hosts[1]])
    assert "HELLO_SOCKET_IFNAME=eth0" in first and "eth1" not in first
    assert "HELLO_SOCKET_IFNAME=eth1" in second and "eth0" not in second
    assert "HELLO_RDMA_DEVICES=rdma0" in first and "HELLO_RDMA_DEVICES=rdma1" in second
    assert "HELLO_GID_INDEX=3" in first and "HELLO_GID_INDEX=4" in second
