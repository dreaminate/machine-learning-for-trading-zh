from pathlib import Path

import yaml

CASE_STUDIES = (
    "etfs",
    "sp500_equity_option_analytics",
    "us_equities_panel",
    "us_firm_characteristics",
)
ITERATION_BUDGETS = {
    # 该值低于相邻配置，因为它来自实测而非沿用：八个 ETF 折在 53 至 110 次交替后收敛，因此 1000 次上限约为最慢折所需次数的九倍，同时可将卡住的折限制在约 13 分钟内（每次约 0.76 秒）。推理见 `git log -1 140b536c`。
    "etfs": 1000,
    "sp500_equity_option_analytics": 10000,
    "us_equities_panel": 10000,
    "us_firm_characteristics": 10000,
}


def test_production_ipca_uses_the_measured_convergent_solver_contract() -> None:
    for case_study in CASE_STUDIES:
        setup_path = Path("case_studies") / case_study / "config" / "setup.yaml"
        setup = yaml.safe_load(setup_path.read_text())
        config = setup["modeling"]["latent_factors"]["model_kwargs"]["ipca"]

        assert int(config["max_iter"]) == ITERATION_BUDGETS[case_study], case_study
        assert float(config["factor_ridge"]) == 0.01, case_study
        assert float(config["gamma_ridge"]) == 0.01, case_study
