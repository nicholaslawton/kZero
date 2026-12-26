import gc
import glob
import itertools
import json
import os
import shutil
import socket
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Tuple, Iterator, List

from torch import nn
from torch.optim import Optimizer

from lib.data.file import DataFile
from lib.data.group import DataGroup
from lib.data.sampler import PositionSampler
from lib.games import Game
from lib.logger import Logger
from lib.network_checkpoint import save_network_checkpoint, load_network_checkpoint
from lib.plotter import LogPlotter, run_with_plotter
from lib.save_onnx import save_onnx, save_muzero_onnx
from lib.selfplay_client import SelfplaySettings, StartupSettings, SelfplayClient
from lib.train import TrainSettings
from lib.util import DEVICE, print_param_count, clean_folder, stochastic_round, json_map

CHECK_BATCH_SIZE = 2
SAVE_BATCH_SIZE = 2
STOP_FLAG_ENV = "STOP_FLAG_PATH"
CHECKPOINT_FLAG_ENV = "CHECKPOINT_FLAG_PATH"
CHECKPOINT_DONE_ENV = "CHECKPOINT_DONE_PATH"


def stop_requested() -> bool:
    path = os.environ.get(STOP_FLAG_ENV)
    if not path:
        return False
    return os.path.exists(path)


def checkpoint_requested() -> bool:
    path = os.environ.get(CHECKPOINT_FLAG_ENV)
    return bool(path) and os.path.exists(path)


@dataclass
class FixedSelfplaySettings:
    game: Game
    muzero: bool
    start_pos: str

    simulations_per_gen: int

    cpu_threads_per_device: int
    gpu_threads_per_device: int
    gpu_batch_size: int
    gpu_batch_size_root: int
    search_batch_size: int

    saved_state_channels: int
    eval_random_symmetries: bool

    def to_startup(self, output_folder: str, first_gen: int):
        return StartupSettings(
            game=self.game.name,
            muzero=self.muzero,
            start_pos=self.start_pos,
            first_gen=first_gen,
            output_folder=os.path.abspath(output_folder),
            games_per_gen=self.simulations_per_gen,
            cpu_threads_per_device=self.cpu_threads_per_device,
            gpu_threads_per_device=self.gpu_threads_per_device,
            gpu_batch_size=self.gpu_batch_size,
            gpu_batch_size_root=self.gpu_batch_size_root,
            search_batch_size=self.search_batch_size,
            saved_state_channels=self.saved_state_channels,
            eval_random_symmetries=self.eval_random_symmetries,
        )


@dataclass
class LoopSettings:
    gui: bool
    root_path: str
    port: int
    wait_for_new_network: bool

    dummy_network: Optional[Callable[[], nn.Module]]
    initial_network: Callable[[], nn.Module]
    initial_data_files: List[DataFile]

    only_generate: bool

    min_buffer_size: int
    max_buffer_size: int

    train_batch_size: int
    samples_per_position: float
    test_fraction: float

    # TODO re-implement testing
    # test_fraction: float
    # eval_steps_per_gen: int

    optimizer: Callable[[Iterator[nn.Parameter]], Optimizer]

    fixed_settings: FixedSelfplaySettings
    selfplay_settings: Optional[SelfplaySettings]
    train_settings: TrainSettings

    sample_muzero_steps: Optional[int]
    sample_include_final: bool
    sample_random_symmetries: bool
    sample_include_full_search: bool = True  # filter to full-search positions only (KataGo-style)

    target_gen: int = 0  # 0 = run indefinitely, train until this generation

    muzero: bool = field(init=False)

    log_path: str = field(init=False)
    selfplay_path: str = field(init=False)
    training_path: str = field(init=False)
    tmp_path: str = field(init=False)

    def __post_init__(self):
        self.muzero = self.sample_muzero_steps is not None
        assert self.muzero == self.fixed_settings.muzero, f"Muzero state mismatch, got steps {self.sample_muzero_steps} but fixed settings {self.fixed_settings.muzero}"

        # Validate required game configuration
        game = self.fixed_settings.game
        assert game.board_size > 0, f"Game '{game.name}' has invalid board_size={game.board_size}. Must be > 0."
        assert game.input_bool_channels > 0, f"Game '{game.name}' has invalid input_bool_channels={game.input_bool_channels}. Must be > 0."
        assert game.policy_size > 0, f"Game '{game.name}' has invalid policy_size={game.policy_size}. Must be > 0."
        assert game.estimate_moves_per_game > 0, f"Game '{game.name}' has invalid estimate_moves_per_game={game.estimate_moves_per_game}. Must be > 0."
        assert len(game.possible_mvs) > 0, f"Game '{game.name}' has no possible moves defined."

        assert self.fixed_settings.simulations_per_gen > 0, f"simulations_per_gen must be > 0, got {self.fixed_settings.simulations_per_gen}."

        self.log_path = os.path.join(self.root_path, "log.npz")
        self.selfplay_path = os.path.join(self.root_path, "selfplay")
        self.training_path = os.path.join(self.root_path, "training")
        self.tmp_path = os.path.join(self.root_path, "tmp")

    @property
    def game_checkpoint_path(self) -> str:
        return os.path.join(self.selfplay_path, "game_checkpoint.json")

    @property
    def game_checkpoint_config_path(self) -> str:
        return os.path.join(self.selfplay_path, "game_checkpoint_config.json")

    def game_checkpoint_config(self) -> dict:
        """Settings that saved in-progress games depend on; they must not change before resuming."""
        return {
            "game": self.fixed_settings.game.name,
            "start_pos": self.fixed_settings.start_pos,
            "games_per_gen": self.fixed_settings.simulations_per_gen,
            "selfplay_settings": self.selfplay_settings.as_dict(),
        }

    def check_game_checkpoint_resumable(self):
        if not os.path.exists(self.game_checkpoint_path):
            return
        try:
            with open(self.game_checkpoint_config_path) as f:
                saved = json.load(f)
        except FileNotFoundError:
            saved = None
        if saved != self.game_checkpoint_config():
            raise ValueError(
                f"Selfplay settings differ from those of the saved games in {self.game_checkpoint_path}. "
                f"Restore the previous settings (see {self.game_checkpoint_config_path}), "
                f"or move the checkpoint away to discard the saved games."
            )

    def request_game_checkpoint(self, client: 'SelfplayClient'):
        if self.muzero:
            raise ValueError("Selfplay checkpoints are only supported for AlphaZero")
        if self.fixed_settings.start_pos != "default":
            raise ValueError("Selfplay checkpoints require the default start position")

        tmp = self.game_checkpoint_config_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.game_checkpoint_config(), f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.game_checkpoint_config_path)
        client.send_checkpoint()

    def calc_batch_count_per_gen(self, estimate_moves_per_simulation: float, do_print: bool) -> float:
        positions_in_buffer = self.max_buffer_size
        samples_per_position = float(self.samples_per_position)

        # this does not depend on gens_in_buffer since that divides itself away
        positions_per_gen = estimate_moves_per_simulation * self.fixed_settings.simulations_per_gen

        samples_per_batch = self.train_batch_size * (1 + (self.sample_muzero_steps or 0))
        batch_count = samples_per_position * positions_per_gen / samples_per_batch

        # extra calculations for prints
        gens_in_buffer = positions_in_buffer / positions_per_gen
        simulations_in_buffer = gens_in_buffer * self.fixed_settings.simulations_per_gen
        samples_per_simulation = samples_per_position * estimate_moves_per_simulation
        samples_per_gen = samples_per_simulation * self.fixed_settings.simulations_per_gen

        if do_print:
            print("Buffer and batch behaviour:")
            print(f"  Simulation:")
            print(f"    {estimate_moves_per_simulation} moves per simulation")
            print(f"  Gen:")
            print(f"    {self.fixed_settings.simulations_per_gen} simulations")
            print(f"    {positions_per_gen} positions")
            print(f"  Buffer:")
            print(f"    {gens_in_buffer:.4} gens")
            print(f"    {simulations_in_buffer:.4} simulations")
            print(f"    {positions_in_buffer} positions")
            print(f"  Sampling rate:")
            print(f"    {samples_per_batch} /batch")
            print(f"    {samples_per_gen:.4} /gen")
            print(f"    {samples_per_simulation:.4} /simulation")
            print(f"    {samples_per_position :.4} /position")
            print(f"Calculated {batch_count:.4} batches per gen")

        return batch_count

    def run_loop(self):
        print(f"Starting loop with cwd {os.getcwd()}")
        assert os.path.exists("./rust") and os.path.exists("./python"), \
            f"Should be run in root kZero folder, got {os.getcwd()}"

        os.makedirs(self.selfplay_path, exist_ok=True)
        os.makedirs(self.training_path, exist_ok=True)
        clean_folder(self.tmp_path)

        start_gen, buffer, logger, network = self.load_start_state()

        def target(plotter: Optional[LogPlotter]):
            if plotter is not None:
                plotter.set_title(f"loop: {self.root_path}")
                plotter.set_can_pause(False)

            self.run_loop_inner(start_gen, buffer, logger, plotter, network)

        if self.gui:
            run_with_plotter(target)
        else:
            target(None)

    def run_loop_inner(
            self,
            start_gen: 'Generation', buffer: 'LoopBuffer',
            logger: Logger, plotter: Optional[LogPlotter],
            network: nn.Module,
    ):
        self.check_game_checkpoint_resumable()

        print("Saving current settings")
        os.makedirs(start_gen.train_path, exist_ok=True)
        with open(start_gen.settings_path, "w") as settings_f:
            json.dump(self, settings_f, default=json_map, indent=2)

        print("Main network parameters:")
        print_param_count(network)

        game = self.fixed_settings.game
        optimizer = self.optimizer(network.parameters())

        startup_settings = self.fixed_settings.to_startup(
            output_folder=self.selfplay_path,
            first_gen=start_gen.gi,
        )

        if buffer.position_count < self.min_buffer_size:
            if self.dummy_network is None:
                initial_onnx_path = None
            else:
                dummy_network = self.dummy_network()
                print("Dummy network parameters:")
                print_param_count(dummy_network)

                initial_onnx_path = self.save_tmp_onnx_network(dummy_network, "network_dummy")
        else:
            initial_onnx_path = self.save_tmp_onnx_network(network, f"network_{start_gen.gi}")

        client = SelfplayClient(self.port)
        monitor_stop = threading.Event()
        monitor_errors = []

        # The main thread can be blocked waiting for selfplay or training, so watch for checkpoint requests here.
        def monitor_checkpoint_request():
            while not monitor_stop.wait(0.5):
                if checkpoint_requested():
                    try:
                        self.request_game_checkpoint(client)
                    except Exception as e:
                        monitor_errors.append(e)
                        client.s.shutdown(socket.SHUT_RDWR)
                    return

        monitor = threading.Thread(target=monitor_checkpoint_request, name="checkpoint-monitor", daemon=True)
        checkpointed = False
        try:
            client.send_startup_settings(startup_settings)
            client.send_new_settings(self.selfplay_settings)
            if initial_onnx_path is None:
                client.send_dummy_network()
            else:
                client.send_new_network(initial_onnx_path)
            monitor.start()

            for gi in itertools.count(start_gen.gi):
                if plotter is not None:
                    plotter.update(logger)
                    plotter.block_while_paused()

                logger.start_batch()
                logger.log("info", "gen", gi)

                print(f"Waiting for gen {gi} simulations")
                gen_start = time.perf_counter()
                update = client.wait_for_update()
                if "Checkpointed" in update:
                    saved = update["Checkpointed"]
                    if saved["index"] != gi:
                        raise RuntimeError(f"Unexpected checkpoint generation, expected {gi} got {saved['index']}")
                    print(
                        f"Selfplay checkpoint saved: generation {gi} with {saved['games']} finished"
                        f" and {saved['active']} in-progress games"
                    )
                    checkpointed = True
                    break
                actual_gi = update["FinishedFile"]["index"]
                logger.log("time", "selfplay", time.perf_counter() - gen_start)
                assert gi == actual_gi, f"Unexpected finished generation, expected {gi} got {actual_gi}"

                if self.only_generate:
                    print("Not training new network, we're only generating data")
                    continue

                gen = Generation.from_gi(self, gi)
                os.makedirs(gen.train_path, exist_ok=True)

                buffer.append(logger, DataFile.open(game, gen.simulations_path))

                if buffer.position_count < self.min_buffer_size:
                    print(f"Not training new network yet, only {buffer.position_count}/{self.min_buffer_size} positions")
                else:
                    if self.wait_for_new_network:
                        client.send_wait_for_new_network()
                    self.evaluate_network(buffer, logger, network)

                    train_sampler = self.sampler(buffer, only_last_gen=False, test=False)

                    positions_per_simulation = buffer.position_count / buffer.simulation_count
                    batch_count_float = self.calc_batch_count_per_gen(positions_per_simulation, False)
                    batch_count = stochastic_round(batch_count_float)
                    logger.log("buffer", "batch_count_float", batch_count_float)
                    logger.log("buffer", "batch_count", batch_count)

                    print(
                        f"Training network on {len(train_sampler.group.positions)}/{buffer.position_count} positions"
                        f" in buffer with batch count {batch_count_float:.4f} -> {batch_count}"
                    )
                    train_start = time.perf_counter()

                    for bi in range(batch_count):
                        if bi != 0:
                            logger.start_batch()

                        train_batch = train_sampler.next_batch_either()
                        self.train_settings.train_step(train_batch, network, optimizer, logger)
                    train_sampler.close()

                    logger.log("time", "train", time.perf_counter() - train_start)

                # Always save the network (even if we didn't train, so this gen is complete and can be loaded)
                state_dict = save_network_checkpoint(network, gen.network_path_state)

                # Export from a fresh CPU copy of the saved state dict, leaving the training module untouched.
                export_network = self.initial_network()
                export_network.load_state_dict(state_dict, strict=True)
                curr_onnx_path = self.save_tmp_onnx_network(export_network, f"network_{gen.gi}")
                assert not os.path.exists(gen.network_path_onnx), f"Output path already exists: {gen.network_path_onnx}"
                shutil.copy2(curr_onnx_path, gen.network_path_onnx)
                del export_network
                gc.collect()

                if buffer.position_count >= self.min_buffer_size:
                    client.send_new_network(curr_onnx_path)

                logger.save(self.log_path)
                Path(gen.finished_path).touch()

                # ONNX retention is managed by the evaluation/retention process.
                # State-dict checkpoints are only needed for recent training resumption.
                gen.cleanup_old_checkpoints(gen.gi, keep_count=3)

                # Check for termination condition. A requested checkpoint takes precedence: the server will save the
                # games after this generation, so keep processing files until it confirms.
                if client.checkpoint_sent or checkpoint_requested():
                    continue
                if self.target_gen > 0 and gi >= self.target_gen:
                    print(f"Reached target_gen={self.target_gen}, terminating training")
                    break
                if stop_requested():
                    print("Stop requested, terminating after completing current generation")
                    break
        finally:
            monitor_stop.set()
            if monitor.is_alive():
                monitor.join()
            if monitor_errors:
                raise RuntimeError("Failed to request selfplay checkpoint") from monitor_errors[0]
            client.send_stop()

        if checkpointed:
            done_path = os.environ.get(CHECKPOINT_DONE_ENV)
            if done_path:
                Path(done_path).touch()

    def load_start_state(self) -> Tuple['Generation', 'LoopBuffer', Logger, nn.Module]:
        game = self.fixed_settings.game
        buffer = LoopBuffer(game, self.max_buffer_size, self.test_fraction)

        for file in self.initial_data_files:
            buffer.append(None, file)
        print(
            f"Initial buffer: {len(buffer.files)} files, {buffer.simulation_count} simulations, {buffer.position_count}")

        for gi in itertools.count():
            gen = Generation.from_gi(self, gi)
            prev = gen.prev

            if os.path.exists(gen.finished_path):
                print(f"Found finished generation {gi}")
                try:
                    buffer.append(None, DataFile.open(game, gen.simulations_path))
                except FileNotFoundError:
                    print(f"Could not find simulations file for gen {gi}, skipping")
            else:
                if prev is None:
                    print("Starting new run")
                    logger = Logger()
                    network = self.initial_network()
                else:
                    print(f"Continuing run, first gen {gi}")
                    logger = Logger.load(self.log_path)
                    network = self.initial_network()
                    load_network_checkpoint(network, prev.network_path_state)
                network.to(DEVICE)
                return gen, buffer, logger, network

    def evaluate_network(self, buffer: 'LoopBuffer', logger: Logger, network):
        setups = [
            ("test-buffer", self.sampler(buffer, only_last_gen=False, test=True)),
            ("test-last", self.sampler(buffer, only_last_gen=True, test=True)),
        ]

        network.eval()
        for prefix, sampler in setups:
            batch = sampler.next_batch_either()
            self.train_settings.evaluate_either_batch(batch, network, logger, prefix)
            sampler.close()

    def save_tmp_onnx_network(self, network, name: str) -> str:
        curr_folder = os.path.join(self.tmp_path, "curr_network")
        clean_folder(curr_folder)

        if self.muzero:
            path = os.path.join(curr_folder, f"{name}_")
            save_muzero_onnx(self.fixed_settings.game, path, network, None)
        else:
            path = os.path.join(curr_folder, f"{name}.onnx")
            save_onnx(self.fixed_settings.game, path, network, None)

        return path

    def sampler(self, buffer: 'LoopBuffer', only_last_gen: bool, test: bool) -> PositionSampler:
        return buffer.sampler(
            batch_size=self.train_batch_size,
            unroll_steps=self.sample_muzero_steps,
            include_final=self.sample_include_final,
            random_symmetries=self.sample_random_symmetries,
            only_last_gen=only_last_gen,
            test=test,
            include_full_search=self.sample_include_full_search,
        )


@dataclass
class Generation:
    settings: 'LoopSettings'
    gi: int
    simulations_path: str
    train_path: str
    network_path_state: str
    network_path_onnx: str
    finished_path: str
    settings_path: str

    @classmethod
    def from_gi(cls, settings: 'LoopSettings', gi: int):
        simulations_path = os.path.join(settings.selfplay_path, f"games_{gi}")
        train_path = os.path.join(settings.training_path, f"gen_{gi}")

        return Generation(
            settings=settings,
            gi=gi,
            simulations_path=simulations_path,
            train_path=train_path,
            network_path_state=os.path.join(train_path, "network.state.pt"),
            network_path_onnx=os.path.join(train_path, "network.onnx"),
            finished_path=os.path.join(train_path, "finished.txt"),
            settings_path=os.path.join(train_path, "settings.json"),
        )

    @property
    def prev(self):
        if self.gi == 0:
            return None
        return Generation.from_gi(self.settings, self.gi - 1)


    def cleanup_old_checkpoints(self, current_gen: int, keep_count: int = 3):
        """
        Remove old state-dict checkpoints to save disk space.
        Legacy TorchScript .pt files are left untouched.
        ONNX files are retained or removed by the external retention manager.
        """
        if keep_count <= 0:
            raise ValueError(f"keep_count must be positive, got {keep_count}")
        if current_gen + 1 <= keep_count:
            return

        training_path = self.settings.training_path
        first_kept_gen = current_gen - keep_count + 1
        print(f"Cleaning up old checkpoints (keeping gen {first_kept_gen} through {current_gen})...")

        kept = []
        removed_files = []

        for gen_dir in sorted(glob.glob(os.path.join(training_path, "gen_*"))):
            try:
                gen_num = int(os.path.basename(gen_dir).split("_")[1])
            except (IndexError, ValueError):
                continue

            if gen_num >= first_kept_gen:
                kept.append(gen_num)
                continue

            network_state = os.path.join(gen_dir, "network.state.pt")

            try:
                if os.path.exists(network_state):
                    os.remove(network_state)
                    removed_files.append(f"gen_{gen_num}/network.state.pt")
            except Exception as e:
                print(f"Warning: Failed to remove {gen_dir}: {e}")

        if kept:
            print(f"Kept recent checkpoint generations: {sorted(kept)}")
        if removed_files:
            print(f"Removed {len(removed_files)} old checkpoint files")


class LoopBuffer:
    def __init__(self, game: Game, target_positions: int, test_fraction: float):
        self.game = game
        self.target_positions = target_positions
        self.test_fraction = test_fraction

        self.position_count = 0
        self.simulation_count = 0
        self.files: List[DataFile] = []

    def append(self, logger: Optional[Logger], file: DataFile):
        assert file.info.game == self.game, f"Expected game {self.game.name}, got game {file.info.game.name}"

        self.files.append(file)
        self.position_count += len(file.positions)
        self.simulation_count += file.info.simulation_count

        while self.position_count - len(self.files[0].positions) > self.target_positions:
            old_file = self.files[0]
            del self.files[0]

            self.position_count -= len(old_file.positions)
            self.simulation_count -= old_file.info.simulation_count
            old_file.close()

        if logger:
            logger.log("buffer", "gens", len(self.files))
            logger.log("buffer", "simulations", self.simulation_count)
            logger.log("buffer", "positions", self.position_count)

            info = file.info

            logger.log("gen-size", "games", info.simulation_count)
            logger.log("gen-size", "positions", info.position_count)
            logger.log("gen-sim-len", "sim length min", info.min_simulation_length)
            logger.log("gen-sim-len", "sim length mean", info.mean_simulation_length)
            logger.log("gen-sim-len", "sim length max", info.max_simulation_length)

            if info.mean_conclusive_game_length is not None:
                logger.log("gen-sim-len", "sim length conclusive mean", info.mean_conclusive_game_length)
            if info.max_conclusive_game_length >= 0:
                logger.log("gen-sim-len", "sim length conclusive max", info.max_conclusive_game_length)
            if info.p50_conclusive_game_length >= 0:
                logger.log("gen-sim-len", "sim length conclusive p50", info.p50_conclusive_game_length)
            if info.p95_conclusive_game_length >= 0:
                logger.log("gen-sim-len", "sim length conclusive p95", info.p95_conclusive_game_length)
            if info.p99_conclusive_game_length >= 0:
                logger.log("gen-sim-len", "sim length conclusive p99", info.p99_conclusive_game_length)

            if info.root_wdl is not None:
                logger.log("gen-root-wdl", "w", info.root_wdl[0])
                logger.log("gen-root-wdl", "d", info.root_wdl[1])
                logger.log("gen-root-wdl", "l", info.root_wdl[2])

            logger.log("gen-legal-moves", "mean", info.mean_available_mv_count)

    def sampler(
            self,
            batch_size: int, unroll_steps: Optional[int], include_final: bool, random_symmetries: bool,
            only_last_gen: bool, test: bool, include_full_search: bool = True
    ):
        files = [self.files[-1]] if only_last_gen else self.files

        if test:
            range_min = 1 - self.test_fraction
            range_max = 1.0
        else:
            range_min = 0.0
            range_max = 1 - self.test_fraction

        group = DataGroup.from_files(self.game, files, range_min, range_max)

        return PositionSampler(
            group,
            batch_size,
            unroll_steps=unroll_steps,
            include_final=include_final,
            include_final_for_each=False,
            random_symmetries=random_symmetries,
            threads=1,
            include_full_search=include_full_search,
        )
