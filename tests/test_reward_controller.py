import pytest

from kirl.config import resolve_train_config
from kirl.engine.reward import HFRewardModelBackend, RemoteRewardModelBackend, VLLMRewardModelBackend
from kirl.reward import RewardController, RewardInput, RewardManager, RewardModelManager
from tests.test_grpo_pipeline import Backend, _capture_trainers, _config, _inputs, pipeline
from tests.test_train_config import _config as config_dict


@pytest.mark.parametrize("workers", [0, 2])
def test_function_controller_session_and_contract(workers):
    controller = RewardController.from_config({"type": "gsm8k_reward", "workers": workers})
    samples = [RewardInput("Q", "#### 3", "3", 0, 0)]
    assert controller.asynchronous == bool(workers)
    with controller.session() as submit:
        assert submit(samples).result() == controller.score(samples)
    assert controller.score(samples).scores == [1.0]
    assert controller.checkpoint_contract() == {
        "aggregation": "mean",
        "terms": [{"name": "gsm8k_reward", "mode": "batch", "kwargs": {}, "weight": 1.0}],
    }


def test_grpo_reuses_controller(tmp_path):
    trainers = []
    inputs = _inputs()
    controller = RewardController.wrap(inputs["reward_fn"])
    inputs["reward_fn"] = controller
    pipeline.train_grpo(
        _config(tmp_path, steps=1), **inputs, generation_backend=Backend(), trainer_factory=_capture_trainers(trainers)
    )
    assert trainers[0].reward_controller is controller


@pytest.mark.parametrize("reward", [{"model": {"backend": "hf"}}, {"type": "model"}, {"model": {}}])
def test_managed_config_never_falls_back_to_gsm8k(reward):
    with pytest.raises(NotImplementedError):
        resolve_train_config(config_dict(reward=reward), external_inputs=True)
    with pytest.raises(NotImplementedError):
        RewardManager.from_config(reward)


def test_mixed_sources_are_rejected():
    with pytest.raises(ValueError, match="either"):
        RewardController.from_config({"model": {}, "functions": [{"name": "gsm8k_reward"}]})


def test_existing_external_scorer_is_a_function():
    config = {"functions": [{"name": "external_model", "kwargs": {"url": "http://localhost:8080"}}]}
    assert isinstance(RewardController.from_config(config).manager, RewardManager)


def test_model_controller_is_reserved():
    manager = RewardModelManager()
    controller = RewardController.wrap(manager)
    for operation in (
        lambda: controller.score([]),
        controller.session,
        controller.checkpoint_contract,
        lambda: manager.prepare([]),
        manager.wake_up,
        manager.sleep,
        manager.close,
    ):
        with pytest.raises(NotImplementedError):
            operation()


@pytest.mark.parametrize("backend", [HFRewardModelBackend, VLLMRewardModelBackend, RemoteRewardModelBackend])
def test_backend_methods_are_reserved(backend):
    instance = backend()
    for operation in (instance.load, lambda: instance.score([]), instance.sleep, instance.wake_up, instance.close):
        with pytest.raises(NotImplementedError):
            operation()
