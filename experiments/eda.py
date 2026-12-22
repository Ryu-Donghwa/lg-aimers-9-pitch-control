"""EDA 그림 4장을 figures/ 에 만들고, README에 쓴 EDA 수치를 출력한다.

저장소 최상위 폴더에서 `python experiments/eda.py`.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(ROOT, "data"))
OUT_DIR = os.path.join(ROOT, "figures")
MIN_PITCHES = 200
TEAM = 13  # F 경기에 항상 등장하는 팀
R_COLOR, F_COLOR = "#1f77b4", "#d94a3d"

# 그림 4에 쓰는 변수: (표시 이름, 열)
VARIABLES = [
    ("투수", "pitcher_id"), ("타자", "batter_id"), ("투타 손 조합", "hands"),
    ("볼카운트", "count"), ("월", "game_month"), ("이닝", "inning"),
    ("점수 차", "score_bin"), ("레버리지(li)", "li_bin"),
    ("요일", "game_dayofweek"), ("주자 상황", "base_state"),
    ("아웃 카운트", "outs_before"), ("초/말", "top_bottom"),
]


def season_by_game_type(df):
    by_type = df.pivot_table(index="season", columns="game_type",
                             values="control_success")
    overall = df.groupby("season")["control_success"].mean()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(overall.index, overall, "--", color="gray", label="전체")
    ax.plot(by_type.index, by_type["R"], "o-", color=R_COLOR, label="R")
    ax.plot(by_type.index, by_type["F"], "o-", color=F_COLOR, label="F")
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


def monthly_by_game_type(df):
    monthly = df.groupby(["season", "game_month", "game_type"])["control_success"].mean()
    seasons = sorted(df["season"].unique())

    fig, ax = plt.subplots(figsize=(11, 4.5))
    for game_type, color in [("R", R_COLOR), ("F", F_COLOR)]:
        for i, season in enumerate(seasons):
            part = monthly.loc[season].xs(game_type, level="game_type")
            x = season + (part.index - 3) / 9  # 3~10월을 한 시즌 폭에 배치
            ax.plot(x, part.values, "o-", ms=4, color=color,
                    label=game_type if i == 0 else None)
    ax.set_xticks([s + 0.4 for s in seasons], [str(s) for s in seasons])
    for season in seasons[1:]:
        ax.axvline(season - 0.1, color="gray", lw=0.5, alpha=0.4)
    ax.set_title("월별 제구 성공률: F의 큰 변화는 시즌과 시즌 사이에 일어난다")
    ax.set_ylabel("성공률")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "3_monthly_by_game_type.png"), dpi=130)
    plt.close(fig)


def variable_information(df):
    """R 경기에서 변수의 그룹 평균만으로 줄일 수 있는 오차 (점수 단위).

    같은 시즌의 결과로 평균을 내므로, 무작위 그룹에서도 생기는 몫
    (그룹 수 / 행 수)을 뺀다. 변수끼리의 상대 크기로만 읽는다.
    """
    r = df[df["game_type"] == "R"].copy()
    r["hands"] = r["pitcher_hand"] * 10 + r["batter_hand"]
    r["count"] = r["balls_before"] * 10 + r["strikes_before"]
    r["score_bin"] = pd.cut(r["score_diff_pitcher_team"],
                            [-999, -5, -2, -1, 0, 1, 4, 999])
    r["li_bin"] = pd.qcut(r["li"], 10, duplicates="drop")

    y = r["control_success"]
    season_mean = r.groupby("season")["control_success"].transform("mean")
    baseline = ((y - season_mean) ** 2).mean()
    seasons = r["season"].nunique()

    result = {}
    for label, column in VARIABLES:
        grouped = r.groupby(["season", column], observed=True)["control_success"]
        fitted = grouped.transform("mean")
        raw = 1 - ((y - fitted) ** 2).mean() / baseline
        chance = (grouped.ngroups - seasons) / len(r)
        result[label] = 100000 * (raw - chance)
    result = pd.Series(result).sort_values()
    print("\n변수별 정보량 (점수 단위)")
    print(result.sort_values(ascending=False).round(0).to_string())

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(result.index, result.values, color=R_COLOR, height=0.6)
    ax.bar_label(bars, labels=[f"{v:,.0f}" for v in result.values], padding=4)
    ax.set_title("R 경기에서 변수 하나가 줄여 주는 오차 (점수 단위)")
    ax.set_xlim(0, result.max() * 1.12)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "4_variable_information.png"), dpi=130)
    plt.close(fig)


def game_type_facts(df):
    """F의 정체와 2023년 급락을 확인하는 수치."""
    involved = (df["pitcher_team_id"] == TEAM) | (df["batter_team_id"] == TEAM)
    print(f"\n팀 {TEAM}이 관여한 투구 비율")
    print(involved.groupby(df["game_type"]).mean().round(4).to_string())

    f = df[df["game_type"] == "F"]
    side = np.where(f["pitcher_team_id"] == TEAM, f"팀{TEAM} 투수", "상대 투수")
    print("\nF 성공률: 팀별")
    print(f.groupby(["season", side])["control_success"].mean().unstack().round(3))

    print("\n같은 투수의 전년 대비 변화 (두 해 모두 50구 이상, 투구 수 가중)")
    for game_type in ["F", "R"]:
        part = df[df["game_type"] == game_type]
        yearly = (part.groupby(["pitcher_id", "season"])["control_success"]
                  .agg(["mean", "size"]).reset_index())
        yearly = yearly[yearly["size"] >= 50]
        league = part.groupby("season")["control_success"].mean()
        for season in range(2020, 2025):
            pairs = yearly[yearly["season"] == season - 1].merge(
                yearly[yearly["season"] == season], on="pitcher_id",
                suffixes=("_prev", "_now"))
            change = pairs["mean_now"] - pairs["mean_prev"]
            weight = np.minimum(pairs["size_prev"], pairs["size_now"])
            print(f"{game_type} {season}: 투수 {len(pairs):3d}명, "
                  f"전체 {league[season] - league[season - 1]:+.3f}, "
                  f"같은 투수 {np.average(change, weights=weight):+.3f}, "
                  f"하락한 투수 {(change < 0).mean():.0%}")

    print("\nR 성공률: 투수 손 - 타자 손")
    r = df[df["game_type"] == "R"]
    print(r.pivot_table(index="season", columns=["pitcher_hand", "batter_hand"],
                        values="control_success").round(3))


def main():
    plt.rcParams["font.family"] = "Malgun Gothic"  # Windows 한글 글꼴
    plt.rcParams["axes.unicode_minus"] = False
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), encoding="utf-8-sig",
                     usecols=[
                         "season", "game_month", "game_dayofweek", "inning",
                         "top_bottom", "game_type", "balls_before",
                         "strikes_before", "outs_before", "base_state",
                         "score_diff_pitcher_team", "li", "pitcher_id",
                         "batter_id", "pitcher_hand", "batter_hand",
                         "pitcher_team_id", "batter_team_id", "control_success",
                     ])
    season_by_game_type(df)
    pitcher_scatter(df)
    monthly_by_game_type(df)
    variable_information(df)
    game_type_facts(df)
    print("\n그림 저장 완료:", OUT_DIR)


if __name__ == "__main__":
    main()
