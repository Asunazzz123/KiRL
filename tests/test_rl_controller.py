import pytest

from kirl.runtime import RLController, RLState


def test_skip_then_success_and_resume():
    controller = RLController()
    publications = []
    for i, skip in enumerate([True, False]):
        controller.collect(lambda state: [(state.round_id, state.policy_version)] * 2)
        for _ in range(2):
            assert controller.microbatch(lambda batch: batch, samples=4) == (i, 0)
        controller.finish(skipped=skip, publish=lambda: publications.append(i))
        controller = RLController(controller.checkpoint())
    assert publications == [1]
    assert controller.state == RLState(2, 1, 1, 16)


def test_cannot_replace_or_publish_incomplete_round():
    controller = RLController()
    controller.collect(lambda state: [1, 2])
    controller.microbatch(lambda batch: batch, samples=1)
    with pytest.raises(RuntimeError, match="updating"):
        controller.collect(lambda state: [3])
    with pytest.raises(RuntimeError, match="updating"):
        controller.finish(skipped=False, publish=lambda: pytest.fail("early publication"))
    with pytest.raises(RuntimeError, match="updating"):
        controller.checkpoint()


def test_publication_failure_blocks_next_round():
    controller = RLController()
    controller.collect(lambda state: [1])
    controller.microbatch(lambda batch: batch, samples=1)

    def fail():
        raise RuntimeError("missing ACK")

    with pytest.raises(RuntimeError, match="missing ACK"):
        controller.finish(skipped=False, publish=fail)
    assert controller.state == RLState(0, 1, 0, 1)
    with pytest.raises(RuntimeError, match="publishing"):
        controller.collect(lambda state: [2])
    with pytest.raises(ValueError, match="completed"):
        RLController(controller.state)


def test_microbatch_failure_does_not_count_samples():
    controller = RLController()
    controller.collect(lambda state: [1])
    with pytest.raises(ZeroDivisionError):
        controller.microbatch(lambda batch: batch / 0, samples=2)
    assert controller.state == RLState()
    with pytest.raises(RuntimeError):
        controller.checkpoint()
