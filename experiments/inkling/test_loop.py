"""Use the real renderer, PPO datum builder, replay and files with a fake Tinker endpoint."""

import asyncio
from contextlib import redirect_stdout
from dataclasses import dataclass
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import IsolatedAsyncioTestCase, main
from unittest.mock import patch
import os

import run_panel as app
from run_panel import pilot, protocol, eval_seeds
from shared import read


@dataclass
class Sequence:
    tokens: list
    logprobs: list
    stop_reason: str = "stop"


@dataclass
class Response:
    sequences: list


class Fake:
    """Select from visible choices only. Include a repeated span to exercise its mask."""

    def __init__(self, backend, session, interrupt=False, mismatch=False):
        self.model_id = session
        self.tok = backend.renderer.tokenizer
        self.steps = 0
        self.interrupt = interrupt
        self.mismatch = mismatch

    async def save_weights_and_get_sampling_client(self, kind):
        assert kind == "snapshot"
        return self

    async def sample(self, *, prompt, num_samples, sampling_params):
        await asyncio.sleep(0)
        assert num_samples == 1
        text = self.tok.decode(prompt.to_ints())
        state, _ = json.JSONDecoder().raw_decode(text[text.index('{"assay_history"') :])
        options = state["available_choices"]
        choice = options[sampling_params.seed % len(options)]
        result = dict(
            action="assay",
            compound_id=choice["compound_id"],
            rationale="Test a legal option.",
        )
        ids = [200001, 200008] + [19] * 88 + [200010, 200001, 200004]
        ids += list(self.tok.encode_ordinary(json.dumps(result))) + [200010, 200006]
        return Response([Sequence(ids, [-2.0] * len(ids))])

    async def forward_backward(self, data, loss, clipping):
        assert loss == "ppo" and clipping == pilot.native.CLIPPING
        outputs = []
        for datum in data:
            lp = datum.loss_fn_inputs["logprobs"].to_torch().clone()
            if self.mismatch:
                lp[-1] -= 2
            outputs.append(dict(logprobs=NS(to_torch=lambda v=lp: v)))
        return NS(loss_fn_outputs=outputs, metrics={"loss:sum": 0.0})

    async def optim_step(self, params):
        if self.interrupt and self.steps == 1:
            raise TimeoutError("fixture interruption")
        self.steps += 1
        metrics = {"unclipped_grad_l2:mean": 0.35}
        return NS(metrics=metrics, model_dump=lambda **kwargs: dict(metrics=metrics))


class Lifecycle(IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.sessions, self.origins = [], []
        self.args = NS(mode="train", width=32)
        self.fail, self.bad = False, False
        self.enterContext(patch.dict(os.environ, INKLING_START_STATE=""))
        self.enterContext(
            patch.object(
                app.tinker, "ServiceClient", side_effect=AssertionError("network")
            )
        )
        self.enterContext(
            patch.object(
                app.tinker, "RestClient", side_effect=AssertionError("network")
            )
        )
        self.enterContext(
            patch.object(
                app.tinker, "AdminClient", side_effect=AssertionError("network")
            )
        )
        self.enterContext(redirect_stdout(io.StringIO()))

        async def connect(b, checkpoint=None):
            self.origins.append(checkpoint)
            b.training = Fake(b, f"fixture-{len(self.sessions)}", self.fail, self.bad)
            self.sessions.append(b.training)
            return dict(model_info=dict(model_data=dict(model_name=app.orig.BASE)))

        async def save_state(b, name):
            path = f"tinker://{b.training.model_id}/weights/{name}"
            b.register_owned(path, "state")
            return path

        self.enterContext(patch.object(app.parent.Backend, "connect", connect))
        self.enterContext(patch.object(app.parent.Backend, "save_state", save_state))

    async def asyncSetUp(self):
        asyncio.get_running_loop().set_debug(False)

    async def test_interrupted_run_replays_and_resumes(self):
        self.fail = True
        with self.assertRaisesRegex(TimeoutError, "fixture interruption"):
            await app.execute(self.args, self.out)
        first = read(self.out / "resume.json")
        self.assertEqual(first["updates"], 1)
        self.fail = False
        await app.execute(self.args, self.out)
        self.assertEqual(self.origins, [None, first["checkpoint"]])
        result = read(self.out / "verified.json")
        self.assertEqual((result["steps"], result["rollouts"]), (4, 64))
        report = read(self.out / "report.json")
        self.assertEqual([x["lag"] for x in report["pairs"]], [0, 0, 1, 1])
        self.assertEqual(report["peak_requests"], 32)
        self.assertTrue(all(g["repeat40_tokens"] > 0 for g in report["groups"]))
        self.assertEqual(sum(s.steps for s in self.sessions), 4)
        self.assertEqual(report["cutoffs"], 0)
        self.assertEqual(report["invalid_including_cutoffs"], 0)

    async def test_reject_before_optimizer(self):
        self.bad = True
        with self.assertRaises(pilot.native.LikelihoodMismatch):
            await app.execute(self.args, self.out)
        self.assertEqual(self.sessions[0].steps, 0)
        self.assertEqual(read(self.out / "resume.json")["updates"], 0)
        with self.assertRaises(RuntimeError):
            app.check_run(self.out)

    async def test_evaluation_replay(self):
        self.args.mode = "evaluate"
        with patch.dict(
            os.environ, INKLING_START_STATE="tinker://fixture/weights/private"
        ):
            await app.execute(self.args, self.out)
        result = read(self.out / "verified.json")["metrics"]
        self.assertEqual(result["rollouts"], 64)
        self.assertEqual(result["invalid_including_cutoffs"], 0)
        self.assertEqual(self.sessions[0].steps, 0)

    async def test_stop(self):
        (self.out / "STOP").touch()
        with self.assertRaises(RuntimeError):
            await app.execute(self.args, self.out)
        self.assertFalse(self.sessions)

    def test_seed_assignment(self):
        seeds = eval_seeds(protocol())
        self.assertEqual(len({s for group in seeds.values() for s in group}), 64)
        self.assertEqual(seeds["CatS"], list(range(847810320, 847810328)))


if __name__ == "__main__":
    main()
