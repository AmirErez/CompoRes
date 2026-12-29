import logging
import os
import queue
import shutil
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import yaml

from src.compores import compores_main
from src.compores.compores_main import OneCaseCombination, ComporesMain
from src.compores.utils import save_file, shuffle_sample_values, shuffle_samples


class TestComporesMain:
    @pytest.fixture(scope="function")
    def logger_mock(self):
        logger = logging.getLogger(__name__)

        yield logger

        if os.path.exists("path"):
            shutil.rmtree("path")

    @pytest.fixture(scope="function")
    def setup_teardown_set_paths(self, tmp_path):
        cfg_file = {
            "PATH_TO_MICROBIOME": os.path.join("path", "to", "microbiome"),
            "PATH_TO_RESPONSE": os.path.join("path", "to", "response"),
            "PATH_TO_METADATA": os.path.join("path", "to", "metadata"),
            "PATH_TO_OUTPUTS": os.path.join("path", "to", "outputs"),
            'TAXA_FILTER': 0.2,
            "OCU_SAMPLING_RATE": 10,
            "MAX_OCU": 500,
            "CODA_METHOD": None,
            "CORR": 'pearson',
            "SHUFFLE": 'response',
            "N_SHUFFLES": 10,
            "SHUFFLE_CYCLES": 3,
            "N_WORKERS": 4,
        }
        yield cfg_file, "suffix1", "suffix2", "suffix3"

    @pytest.fixture(scope="function")
    def setup_teardown_set_paths_underscore(self, tmp_path):
        cfg_file = {
            "PATH_TO_MICROBIOME": os.path.join("path", "to", "microbiome"),
            "PATH_TO_RESPONSE": os.path.join("path", "to", "response"),
            "PATH_TO_METADATA": os.path.join("path", "to", "metadata"),
            "PATH_TO_OUTPUTS": os.path.join("path", "to", "outputs"),
            'TAXA_FILTER': 0.2,
            "OCU_SAMPLING_RATE": 10,
            "MAX_OCU": 500,
            "CODA_METHOD": None,
            "CORR": 'pearson',
            "SHUFFLE": 'response',
            "N_SHUFFLES": 10,
            "SHUFFLE_CYCLES": 3,
            "N_WORKERS": 4,
        }
        yield cfg_file, "suffix1", "suffix_underscore", "suffix3"

    @pytest.fixture(scope="function")
    def setup_teardown_set_config(self, tmp_path):
        cfg_file = {
            "GROUP1": "50otu",
            "GROUP2": "200samples",
            "GROUP3": "synthetic",
            "PATH_TO_MICROBIOME": os.path.join(
                os.path.dirname(__file__), "data", "artificial_experiment_data", "microbiome"
            ),
            "PATH_TO_RESPONSE": os.path.join(
                os.path.dirname(__file__), "data", "artificial_experiment_data", "response"
            ),
            "PATH_TO_METADATA": os.path.join(
                os.path.dirname(__file__), "data", "artificial_experiment_data", "metadata"
            ),
            "PATH_TO_OUTPUTS": os.path.join(tmp_path, "artificial_experiment_output"),
            'TAXA_FILTER': 0.2,
            'OCU_SAMPLING_RATE': 1,
            'MAX_OCU': 800,
            "CODA_METHOD": "pairs",
            "SPARCCKIT_MAX_ITER": 100,
            "OUTLIERS_REMOVAL": False,
            "CORR": "pearson",
            "SHUFFLE": "microbiome",
            "N_SHUFFLES": 10,
            "SHUFFLE_CYCLES": 3,
            "N_WORKERS": None,
            "METAFILE": os.path.join(
                os.path.dirname(__file__), "data", "artificial_experiment_data", "metafile.tsv"
            ),
        }

        temp_path = os.path.join(tmp_path, "config.yml")
        with open(temp_path, 'w') as file:
            yaml.dump(cfg_file, file, default_flow_style=False)

        yield temp_path

    @pytest.fixture(scope="function")
    def setup_teardown_get_response_list(self, tmp_path):
        path = tmp_path / "artificial_experiment_output/compores_basic_results/50otu-200samples-synthetic/pairs/"
        response_tags = pd.Series(["response_1_full", "response_2_full", "response_22_full"])
        partial_tag = "response_2", "response_3"
        expected_tags = ["response_2_full"]
        expected_index = [1]

        os.makedirs(path, exist_ok=True)
        response_tags.to_pickle(os.path.join(path, "response_index.pkl"))

        yield path, partial_tag, list(zip(expected_index, expected_tags))

    @pytest.fixture(scope="function")
    def setup_teardown_get_response_list_none(self, tmp_path):
        path = tmp_path / "artificial_experiment_output/compores_basic_results/50otu-200samples-synthetic/pairs/"
        partial_tag = None

        response_tags = pd.Series(["response_1_full", "response_2_full", "response_22_full"])
        os.makedirs(path, exist_ok=True)
        response_tags.to_pickle(os.path.join(path, "response_index.pkl"))

        yield path, partial_tag, list(enumerate(response_tags))

    @pytest.fixture(scope="function")
    def setup_teardown_fetch_full_target_response_label_exit(self, tmp_path):
        path = tmp_path / "artificial_experiment_output/compores_basic_results/50otu-200samples-synthetic/CLR/"
        partial_tag = 'response_3'

        response_tags = pd.Series(['response_1_full', 'response_2_full'])
        os.makedirs(path, exist_ok=True)
        response_tags.to_pickle(os.path.join(path, 'response_index.pkl'))

        yield path, partial_tag

    def test_set_paths(self, logger_mock, setup_teardown_set_paths):
        # Given parameters for set_paths
        logger = logger_mock
        cfg_file, s1, s2, s3 = setup_teardown_set_paths

        tested_class = OneCaseCombination(logger, cfg_file, True, s1, s2, s3)
        # When calling set_paths
        tested_class.set_paths()

        # Expected paths based on the sample parameters
        expected_result = (
            os.path.join("path", "to", "metadata", "suffix1-suffix2-metadata.tsv"),
            os.path.join("path", "to", "outputs", "preprocessing_results", "microbiome", "OCUs"),
            os.path.join("path", "to", "outputs", "preprocessing_results", "response", "suffix1-suffix2.tsv"),
        )

        # Then compare the actual result with the expected result
        assert (
                   tested_class.meta_data,
                   tested_class.ocu_clustering_results_path,
                   tested_class.path_to_prepared_response
               ) == expected_result

    def test_set_paths_underscore(self, logger_mock, setup_teardown_set_paths_underscore):
        # Given parameters for set_paths
        logger = logger_mock
        cfg_file, s1, s2, s3 = setup_teardown_set_paths_underscore

        tested_class = OneCaseCombination(logger, cfg_file, True, s1, s2, s3)
        # When calling set_paths
        tested_class.set_paths()

        # Expected paths based on the sample parameters
        expected_result = (
            os.path.join("path", "to", "metadata", "suffix1-suffix_underscore-metadata.tsv"),
            os.path.join("path", "to", "outputs", "preprocessing_results", "microbiome", "OCUs"),
            os.path.join("path", "to", "outputs", "preprocessing_results", "response", "suffix1-suffix_underscore.tsv"),
        )

        # Then compare the actual result with the expected result
        assert (
                   tested_class.meta_data,
                   tested_class.ocu_clustering_results_path,
                   tested_class.path_to_prepared_response
               ) == expected_result

    def test_set_paths_output_path_key_error(self, tmp_path):
        # Given parameters for set_paths
        cfg_file = {
            "PATH_TO_MICROBIOME": os.path.join("path", "to", "microbiome"),
            "PATH_TO_RESPONSE": os.path.join("path", "to", "response"),
            "PATH_TO_METADATA": os.path.join("path", "to", "metadata"),
            "CODA_METHOD": 'pairs',
            "CORR": 'pearson',
        }
        with open(tmp_path / 'config.yml', 'w') as file:
            yaml.dump(cfg_file, file, default_flow_style=False)

        with pytest.raises(KeyError) as exc_info:
            ComporesMain(str(tmp_path / 'config.yml'))

        assert "Check the `PATH_TO_OUTPUTS` parameter value in the config file" in str(exc_info.value)

    def test_set_paths_output_path_type_error(self, tmp_path):
        # Given parameters for set_paths
        cfg_file = {
            "PATH_TO_MICROBIOME": os.path.join("path", "to", "microbiome"),
            "PATH_TO_RESPONSE": os.path.join("path", "to", "response"),
            "PATH_TO_METADATA": os.path.join("path", "to", "metadata"),
            "PATH_TO_OUTPUTS": None,
            "CODA_METHOD": 'pairs',
            "CORR": 'pearson',
        }
        with open(tmp_path / 'config.yml', 'w') as file:
            yaml.dump(cfg_file, file, default_flow_style=False)

        with pytest.raises(TypeError) as exc_info:
            ComporesMain(str(tmp_path / 'config.yml'))

        assert "Check the `PATH_TO_OUTPUTS` parameter value in the config file" in str(exc_info.value)

    def test_close(self, logger_mock, setup_teardown_set_config):
        logger = logger_mock
        temp_path = setup_teardown_set_config
        tested_class = ComporesMain(temp_path)
        tested_class.logger = logger
        mock_handler1 = logging.StreamHandler()
        mock_handler2 = logging.FileHandler("test.log")
        tested_class.logger.handlers = [mock_handler1, mock_handler2]
        tested_class.close()
        assert len(tested_class.logger.handlers) == 0

        # clean up
        file = os.path.join(os.path.dirname(__file__), "test.log")
        if os.path.exists(file):
            os.remove(file)

    def test_set_n_workers_from_none(self, logger_mock, setup_teardown_set_config):
        logger = logger_mock
        temp_path = setup_teardown_set_config

        tested_class = ComporesMain(temp_path)
        tested_class.logger = logger
        tested_class.set_n_workers()

        # Expected paths based on the sample parameters
        cpu_count = tested_class._get_total_cpu_count()
        expected_n_workers = max(2, (cpu_count // 2 // 4) * 4) if cpu_count > 2 else 1

        # Clean up
        tested_class.logger_instance.cleanup_logger_file_handlers()

        # Then compare the actual result with the expected result
        assert tested_class.n_workers == expected_n_workers

    def test_mean_log_score_over_otu_clustering(self):
        input_dict = {
            "50otu_200samples_synthetic": {
                3: np.array([0.05, 0.15, 0.25]),
                4: np.array([0.15, 0.25, 0.35])
            }
        }

        expected_dict = {
            "50otu_200samples_synthetic": np.array([2.44642613, 1.64170717, 1.21805824])
        }

        actual_dict = OneCaseCombination.mean_log_score_over_otu_clustering(input_dict)

        are_equal_with_tolerance = np.allclose(
            actual_dict["50otu_200samples_synthetic"], expected_dict["50otu_200samples_synthetic"], rtol=1e-5, atol=1e-8
        )

        assert are_equal_with_tolerance

    def test_fetch_full_target_response_label_exit(
            self, setup_teardown_fetch_full_target_response_label_exit, setup_teardown_set_config
    ):
        config_path = setup_teardown_set_config
        response_index_path, partial_tag = setup_teardown_fetch_full_target_response_label_exit
        compores_main = ComporesMain(config_path)

        # Catch the exit call
        with pytest.raises(SystemExit) as exc_info:
            compores_main.generate_otu_p_value_summary_data(partial_tag)
        assert "1" in str(exc_info.value)

    def test_fetch_first_response_tag(self, monkeypatch, tmp_path):

        path_to_ranking = tmp_path / "ranking"
        n_shuffle_cycles = 5

        def mock_listdir(path):
            return [f"{n_shuffle_cycles}.csv"]

        def mock_read_csv(filepath_or_buffer):
            return pd.DataFrame(
                [2.2, 2.0, 1.8], index = ["response_2_e", "response_1_b", "response_3_x"]
            ).reset_index()

        monkeypatch.setattr(os, "listdir", mock_listdir)
        monkeypatch.setattr(pd, "read_csv", mock_read_csv)

        response_tag = ComporesMain.fetch_first_response_tag(path_to_ranking, n_shuffle_cycles)
        assert response_tag == "response_2_e"

    def test_extract_response_tags(self, logger_mock, setup_teardown_set_paths, monkeypatch, tmp_path):

        logger = logger_mock
        cfg_file, s1, s2, s3 = setup_teardown_set_paths

        def mock_read_parquet(filepath_or_buffer):
            return pd.DataFrame({
                'feature1': [1, 2, 3],
                'feature2': [4, 5, 6],
                'feature3\nwith_newline': [7, 8, 9]
            })

        monkeypatch.setattr(pd, "read_parquet", mock_read_parquet)
        expected_response_tags = ['response_1_feature1', 'response_2_feature2', 'response_3_feature3']

        tested_class = OneCaseCombination(logger, cfg_file, True, s1, s2, s3)
        tested_class.path_to_prepared_response = tmp_path / "response.parquet"
        tested_class.extract_response_tags()

        assert tested_class.response_index == expected_response_tags

    def test_combine_batch_dictionaries_to_ocu(self, logger_mock, setup_teardown_set_paths, tmp_path):

        logger = logger_mock
        cfg_file, s1, s2, s3 = setup_teardown_set_paths

        mock_batch_structure = [[1, 2, 3], [4, 5, 6]]
        mock_batch_dictionaries = {
            "1-3": {"V-I-P": {22: {3: 0.7, 2: 0.6, 1: 0.5}, 37: {1: 0.8, 2: 0.9, 3: 1.0}}},
            "4-6": {"V-I-P": {22: {4: 0.8, 5: 0.9, 6: 1.0}, 37: {5: 1.2, 4: 1.1, 6: 1.3}}},
        }
        # Save the mock dictionaries according to the mock batch structure in the temp directory
        for key, value in mock_batch_dictionaries.items():
            save_file(mock_batch_dictionaries[key], "mock_dict_name.pkl", tmp_path / key)

        expected_combined_dictionary = {
            "V-I-P": {
                22: {1: 0.5, 2: 0.6, 3: 0.7, 4: 0.8, 5: 0.9, 6: 1.0},
                37: {1: 0.8, 2: 0.9, 3: 1.0, 4: 1.1, 5: 1.2, 6: 1.3}
            }
        }

        tested_class = OneCaseCombination(logger, cfg_file, True, s1, s2, s3)
        tested_class.intermediate_results_path = tmp_path

        tested_class.combine_batch_dictionaries_to_ocu("mock_dict_name", mock_batch_structure)

        # Check if the combined dictionary is saved correctly
        combined_dict_path = tmp_path / "mock_dict_name.pkl"
        assert os.path.exists(combined_dict_path)

        # Read the combined dictionary and verify its structure
        saved_dict = pd.read_pickle(combined_dict_path)
        assert "V-I-P" in saved_dict
        assert 22 in saved_dict["V-I-P"]
        assert 37 in saved_dict["V-I-P"]
        assert [1, 2, 3, 4, 5, 6] == list(saved_dict["V-I-P"][22].keys())
        assert [1, 2, 3, 4, 5, 6] == list(saved_dict["V-I-P"][37].keys())
        assert saved_dict["V-I-P"][22] == expected_combined_dictionary["V-I-P"][22]
        assert saved_dict["V-I-P"][37] == expected_combined_dictionary["V-I-P"][37]

    def test_combine_batch_dictionaries_to_ocu_nested(self, logger_mock, setup_teardown_set_paths, tmp_path):

        logger = logger_mock
        cfg_file, s1, s2, s3 = setup_teardown_set_paths

        mock_batch_structure = [[1, 2], [3]]
        mock_batch_dictionaries = {
            "1-2": {"V-I-P": {
                22: {2: {"s": 0.1, "p": 0.2}, 1: {"s": 0.3, "p": 0.4}},
                37: {1: {"s": 0.1, "p": 0.2}, 2: {"s": 0.3, "p": 0.9}}}},
            "3-3": {"V-I-P": {22: {3: {"s": 0.5, "p": 0.05}}, 37: {3: {"s": 0.3, "p": 0.9}}}},
        }
        # Save the mock dictionaries according to the mock batch structure in the temp directory
        for key, value in mock_batch_dictionaries.items():
            save_file(mock_batch_dictionaries[key], "mock_dict_name.pkl", tmp_path / key)

        expected_combined_dictionary = {
            "V-I-P": {
                22: {1: {"s": 0.3, "p": 0.4}, 2: {"s": 0.1, "p": 0.2}, 3: {"s": 0.5, "p": 0.05}},
                37: {1: {"s": 0.1, "p": 0.2}, 2: {"s": 0.3, "p": 0.9}, 3: {"s": 0.3, "p": 0.9}}
            }
        }

        tested_class = OneCaseCombination(logger, cfg_file, True, s1, s2, s3)
        tested_class.intermediate_results_path = tmp_path

        tested_class.combine_batch_dictionaries_to_ocu("mock_dict_name", mock_batch_structure)

        # Check if the combined dictionary is saved correctly
        combined_dict_path = tmp_path / "mock_dict_name.pkl"
        assert os.path.exists(combined_dict_path)

        # Read the combined dictionary and verify its structure
        saved_dict = pd.read_pickle(combined_dict_path)
        assert "V-I-P" in saved_dict
        assert 22 in saved_dict["V-I-P"]
        assert 37 in saved_dict["V-I-P"]
        assert [1, 2, 3] == list(saved_dict["V-I-P"][22].keys())
        assert [1, 2, 3] == list(saved_dict["V-I-P"][37].keys())
        assert saved_dict["V-I-P"][22] == expected_combined_dictionary["V-I-P"][22]
        assert saved_dict["V-I-P"][37] == expected_combined_dictionary["V-I-P"][37]

    def test_get_response_info(self, setup_teardown_set_config, setup_teardown_get_response_list):
        config_path = setup_teardown_set_config
        response_index_path, partial_tag, expected_tag_info = setup_teardown_get_response_list

        compores_main = ComporesMain(config_path)
        result = compores_main._get_response_info('pairs', "50otu-200samples-synthetic", partial_tag)
        assert result == expected_tag_info

    def test_get_response_info_none(self, setup_teardown_set_config, setup_teardown_get_response_list_none):
        config_path = setup_teardown_set_config
        response_index_path, partial_tag, expected_tag_info = setup_teardown_get_response_list_none

        compores_main = ComporesMain(config_path)
        result = compores_main._get_response_info('pairs', "50otu-200samples-synthetic", partial_tag)
        assert result == expected_tag_info


class TestShuffleCycles:
    @pytest.fixture
    def case(self, tmp_path):
        case = OneCaseCombination.__new__(OneCaseCombination)
        case.logger = mock.Mock()
        case.intermediate_results_path = str(tmp_path / "intermediate")
        case.log_files_path = str(tmp_path)
        case.path_to_prepared_response = str(tmp_path / "response.parquet")
        case.shuffle_method, case.coda_method = "response", "CLR"
        case.corr_type, case.plotting_flag = "pearson", False
        pd.DataFrame(np.ones((3, 5)), columns=[f"r{i}" for i in range(5)]).to_parquet(case.path_to_prepared_response)
        return case

    def test_a_later_cycle_stops_when_the_earlier_shuffles_are_stored_in_other_batches(self, case):
        # As left by a run in batches of 100: one folder for all five responses
        os.makedirs(os.path.join(case.intermediate_results_path, "0-4"))
        with pytest.raises(ValueError, match="batches of another size"):
            case.pool_run_compores_shuffles_over_preprocessed_case(shuffling_cycle=2)

    @pytest.mark.parametrize("log_ratios, fails, expected_missing", [
        ([0.5, 0.5, 0.5], False, True), ([0.1, 0.2, 0.4], False, False), ([0.1, 0.2, 0.4], True, True)
    ])
    def test_a_shuffle_without_a_correlation_is_recorded_as_missing(
            self, case, monkeypatch, log_ratios, fails, expected_missing
    ):
        analysis = mock.Mock()
        analysis.get_results.return_value = pd.DataFrame(
            {"Final_LR_Value": log_ratios, "Response": [1.0, 2.0, 3.0], "NUM_OCU": ["ocu_1"] * 3}
        )
        if fails:
            analysis.run_analysis.side_effect = RuntimeError("failed shuffle")
        monkeypatch.setattr(compores_main, "CompoRes", mock.Mock(return_value=analysis))
        values, exceptions = np.full(2, np.nan), queue.Queue()
        case.run_comp_shuffles_in_process_thread_task(
            1, "response_1", pd.Series([1.0, 2.0, 3.0]), pd.DataFrame(np.ones((3, 2))), 2, values,
            ([None] * 2, [None] * 2), exceptions
        )
        assert np.isnan(values[0]) and np.isnan(values[1]) == expected_missing
        assert exceptions.empty() == (not fails)


class TestShufflesAreIndependent:
    """The shuffles of different cycles must differ, although the workers of every cycle may start from the same random
    state, as forked processes do."""

    N_SHUFFLES = 10

    @pytest.fixture
    def case(self, monkeypatch):
        case = OneCaseCombination.__new__(OneCaseCombination)
        case.logger = mock.Mock()
        case.n_shuffles = self.N_SHUFFLES

        def shuffle_task(index, tag, value, microbiome, total_ocu, pcc_shuffle_array, taxa_arrays, exception_queue):
            shuffled = shuffle_sample_values(shuffle_samples(microbiome))
            pcc_shuffle_array[index] = abs(np.corrcoef(shuffled.iloc[:, 0], value)[0, 1])

        monkeypatch.setattr(case, "run_comp_shuffles_in_process_thread_task", shuffle_task, raising=False)
        return case

    def test_cycles_do_not_repeat_shuffles(self, case):
        rng = np.random.default_rng(0)
        microbiome = pd.DataFrame(rng.normal(size=(30, 4)))
        response = pd.Series(rng.normal(size=30))
        values = np.full(3 * self.N_SHUFFLES, np.nan)
        for cycle in range(3):
            np.random.seed(1)  # the state that every forked worker would inherit
            case.run_comp_shuffles_process_response_subtask(
                0, "response_1", microbiome, response, 4, cycle * self.N_SHUFFLES, values, (None, None), 0.5
            )
        assert not np.isnan(values).any()
        assert len(np.unique(values)) == values.size


class SerialExecutor:
    """Runs the tasks of a process pool in the process of the test."""

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    @staticmethod
    def submit(function, *args, **kwargs):
        result = function(*args, **kwargs)
        return mock.Mock(result=lambda: result)


@pytest.mark.parametrize("finished_cycles, n_shuffles", [([5, 5], 5), ([5, 5], 8), ([5, 5], 3)])
def test_a_cycle_added_to_a_finished_run_keeps_all_shuffles(monkeypatch, finished_cycles, n_shuffles):
    case = OneCaseCombination.__new__(OneCaseCombination)
    case.s1, case.s2, case.s3 = "a", "b", "c"
    case.state = {"a-b-c": {"run_comp_shuffle_iter": list(finished_cycles)}}
    case.n_shuffles, case.shuffle_cycles, case.workers_num = n_shuffles, len(finished_cycles) + 1, 1
    case.plotting_flag, case.logger, case.response_index = False, mock.Mock(), ["response_1"]

    def shuffle_task(index, tag, value, microbiome, total_ocu, pcc_shuffle_array, taxa_arrays, exception_queue):
        pcc_shuffle_array[index] = 0.5 + index / 1000
        taxa_arrays[0][index] = f"new_{index}"

    monkeypatch.setattr(case, "run_comp_shuffles_in_process_thread_task", shuffle_task, raising=False)
    monkeypatch.setattr(compores_main, "ProcessPoolExecutor", SerialExecutor)
    monkeypatch.setattr(compores_main, "as_completed", list)
    stored = np.linspace(0.1, 0.4, sum(finished_cycles))
    arguments = dict(
        exp_name="a-b-c", total_ocu_num=2, microbiome=pd.DataFrame(np.ones((3, 2))),
        response_df=pd.DataFrame({"response_1": [1.0, 2.0, 3.0]}), r_values_array=np.array([0.6]),
        pcc_shuffle_arrays={0: stored.copy()},
        taxa_shuffle_array_tuples={0: (["old"] * stored.size, [None] * stored.size)},
        shuffling_cycle=len(finished_cycles) + 1, batch_indices=[0]
    )
    result = case.run_comp_shuffles_process_task(**arguments)[2]
    values, taxa = result["pcc_shuffle_arrays"][0], result["taxa_shuffle_array_tuples"][0]
    assert values.size == len(taxa[0]) == len(taxa[1]) == stored.size + n_shuffles
    np.testing.assert_array_equal(values[:stored.size], stored)
    assert not np.isnan(values).any() and taxa[0][stored.size:] == [f"new_{i}" for i in range(stored.size, values.size)]
