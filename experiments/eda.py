"""EDA 그림 2장을 figures/ 에 만든다. 저장소 최상위 폴더에서 `python experiments/eda.py`."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(ROOT, "data"))
OUT_DIR = os.path.join(ROOT, "figures")
MIN_PITCHES = 200


def season_by_game_type(df):
    by_type = df.pivot_table(index="season", columns="game_type",
                             values="control_success")
    overall = df.groupby("season")["control_success"].mean()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(overall.index, overall, "--", color="gray", label="전체")
    ax.plot(by_type.index, by_type["R"], "o-", label="R")
    ax.plot(by_type.index, by_type["F"], "o-", color="#d94a3d", label="F")
    ax.set_title("시즌별 제구 성공률: F는 2023년에 급락")
    ax.set_ylabel("성공률")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "1_season_by_game_type.png"), dpi=130)
    plt.close(fig)


def pitcher_scatter(df):
    career = df.groupby("pitcher_id")["control_success"].agg(["mean", "size"])
    yearly = (df.groupby(["pitcher_id", "season"])["control_success"]
              .agg(["mean", "size"]).reset_index())
    pairs = yearly.merge(yearly.assign(season=yearly["season"] - 1),
                         on=["pitcher_id", "season"], suffixes=("", "_next"))
    pairs = pairs[(pairs["size"] >= MIN_PITCHES) & (pairs["size_next"] >= MIN_PITCHES)]
    corr = pairs["mean"].corr(pairs["mean_next"])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(career["size"], career["mean"], s=10, alpha=0.5)
    axes[0].set_xscale("log")
    axes[0].axhline(df["control_success"].mean(), color="gray", ls="--")
    axes[0].set_title("투수별 투구 수와 성공률")
    axes[0].set_xlabel("투구 수 (로그)")
    axes[0].set_ylabel("성공률")
    axes[1].scatter(pairs["mean"], pairs["mean_next"], s=10, alpha=0.5)
    axes[1].plot([0.3, 0.75], [0.3, 0.75], color="gray", ls="--")
    axes[1].set_title(f"올해와 다음 해 성공률 (상관계수 {corr:.2f})")
    axes[1].set_xlabel("올해")
    axes[1].set_ylabel("다음 해")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "2_pitcher_scatter.png"), dpi=130)
    plt.close(fig)


def main():
    plt.rcParams["font.family"] = "Malgun Gothic"  # Windows 한글 글꼴
    plt.rcParams["axes.unicode_minus"] = False
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), encoding="utf-8-sig",
                     usecols=["season", "game_type", "pitcher_id", "control_success"])
    season_by_game_type(df)
    pitcher_scatter(df)
    print("저장 완료:", OUT_DIR)


if __name__ == "__main__":
    main()
