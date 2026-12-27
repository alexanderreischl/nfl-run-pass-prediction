# %% Imports

import nflreadpy as nfl
import pandas as pd

from datetime import datetime
from zoneinfo import ZoneInfo
from nflreadpy.config import update_config

from config import (
    HISTORICAL_DATA_PATH,
    TEST_DATA_PATH,
    REPLAY_DATA_PATH,
    LIVE_REPLAY_DATA_PATH,
    LIVE_HISTORICAL_STATS_PATH,
    TEST_SEASON,
    TEST_CUTOFF
)

from feature_engineering import (
    build_features,
    features
)


# %% Configuration

update_config(cache_mode="off")

SCORE_COLUMNS = [
    "home_team",
    "away_team",
    "posteam_score",
    "defteam_score",
    "total_home_score",
    "total_away_score"
]

DISTANCE_CATEGORIES = [
    "Short",
    "Medium",
    "Long",
    "Very Long",
    "Parkplatz"
]


# %% Load New Completed Games

def load_new_games(raw_columns):

    current_season = nfl.get_current_season()

    seasons = list(
        range(TEST_SEASON, current_season + 1)
    )

    today = pd.Timestamp(
        datetime.now(
            ZoneInfo("America/New_York")
        ).date()
    )

    schedule = nfl.load_schedules(
        seasons
    ).to_pandas()

    schedule["gameday"] = pd.to_datetime(
        schedule["gameday"]
    )

    completed_games = schedule.loc[
        schedule["home_score"].notna()
        & schedule["away_score"].notna()
        & (
            schedule["gameday"]
            >= pd.Timestamp(TEST_CUTOFF)
        )
        & (schedule["gameday"] < today)
    ].copy()

    game_ids = completed_games["game_id"]

    if completed_games.empty:

        print("No new completed games.")

        return pd.DataFrame(
            columns=list(
                dict.fromkeys(
                    raw_columns + SCORE_COLUMNS
                )
            )
        )

    download_columns = list(
        dict.fromkeys(
            raw_columns + SCORE_COLUMNS
        )
    )

    pbp = (
        nfl.load_pbp(
            sorted(
                completed_games["season"]
                .astype(int)
                .unique()
                .tolist()
            )
        )
        .select(download_columns)
        .to_pandas()
    )

    new_plays = pbp[
        pbp["game_id"].isin(game_ids)
    ].copy()

    new_plays = new_plays.sort_values(
        ["game_id", "play_id"]
    )

    # Ensure all eligible completed games are available

    missing_games = (
        set(game_ids)
        - set(new_plays["game_id"])
    )

    if missing_games:

        raise ValueError(
            f"Missing play-by-play data: {missing_games}"
        )

    # Compare final PBP scores with schedule results

    final_scores = (
        new_plays
        .groupby("game_id")[
            [
                "total_home_score",
                "total_away_score"
            ]
        ]
        .last()
        .reset_index()
    )

    score_check = completed_games.merge(
        final_scores,
        on="game_id",
        validate="one_to_one"
    )

    valid_scores = (
        score_check["home_score"].eq(
            score_check["total_home_score"]
        )
        & score_check["away_score"].eq(
            score_check["total_away_score"]
        )
    )

    if not valid_scores.all():

        raise ValueError(
            "Play-by-play data may be incomplete."
        )

    return new_plays


# %% Build Updated Replay Dataset

def build_live_replay(
    engineered_data,
    new_plays,
    frozen_replay
):

    if new_plays.empty:

        return frozen_replay.copy()

    new_game_ids = new_plays["game_id"].unique()

    new_rows = engineered_data[
        engineered_data["game_id"].isin(
            new_game_ids
        )
    ].copy()

    metadata_columns = [
        "game_id",
        "game_date",
        "week",
        "play_id",
        "desc"
    ]

    replay = new_rows[
        features + metadata_columns
    ].copy()

    replay["actual_play"] = (
        new_rows["target"].to_numpy()
    )

    replay["game_date"] = pd.to_datetime(
        replay["game_date"]
    ).dt.strftime("%Y-%m-%d")

    # Add pre-snap scoreboard information

    score_data = new_plays[
        [
            "game_id",
            "play_id",
            "posteam",
            "home_team",
            "away_team",
            "posteam_score",
            "defteam_score"
        ]
    ].copy()

    replay = replay.merge(
        score_data,
        on=["game_id", "play_id", "posteam"],
        how="left",
        validate="one_to_one"
    )

    offense_is_home = (
        replay["posteam"] == replay["home_team"]
    )

    replay["total_home_score"] = (
        replay["posteam_score"].where(
            offense_is_home,
            replay["defteam_score"]
        )
    )

    replay["total_away_score"] = (
        replay["defteam_score"].where(
            offense_is_home,
            replay["posteam_score"]
        )
    )

    # Validate pre-snap score differential

    calculated_diff = (
        replay["posteam_score"]
        - replay["defteam_score"]
    )

    assert calculated_diff.eq(
        replay["score_differential"]
    ).all(), "Score differential mismatch"

    replay = replay.drop(
        columns=[
            "posteam_score",
            "defteam_score"
        ]
    )

    # Preserve the existing dataset schema

    replay = replay[
        frozen_replay.columns
    ]

    replay = replay.astype(
        frozen_replay.dtypes.to_dict()
    )

    # Combine frozen and new replay data

    live_replay = pd.concat(
        [frozen_replay, replay],
        ignore_index=True
    )

    live_replay = live_replay.sort_values(
        ["game_id", "play_id"]
    ).reset_index(drop=True)

    return live_replay


# %% Calculate Current Team Statistics

def build_live_team_stats(history):

    history = history.copy()

    history["game_date"] = pd.to_datetime(
        history["game_date"]
    )

    data_through = history[
        "game_date"
    ].max().date()

    records = []

    for role, team_column in [
        ("offense", "posteam"),
        ("defense", "defteam")
    ]:

        game_stats = history.groupby(
            [team_column, "game_id", "game_date"],
            as_index=False
        ).agg(
            passes=("is_pass", "sum"),
            plays=("is_pass", "size")
        )

        game_stats = game_stats.sort_values(
            [team_column, "game_date", "game_id"]
        )

        last_five = (
            game_stats
            .groupby(team_column)
            .tail(5)
        )

        last_five_stats = (
            last_five
            .groupby(team_column)[
                ["passes", "plays"]
            ]
            .sum()
        )

        last_five_stats["pass_rate"] = (
            last_five_stats["passes"]
            / last_five_stats["plays"]
        )

        situational_stats = history.groupby(
            [
                team_column,
                "down",
                "distance_category"
            ],
            observed=True
        ).agg(
            passes=("is_pass", "sum"),
            plays=("is_pass", "size")
        )

        for team in last_five_stats.index:

            prior = last_five_stats.loc[
                team, "pass_rate"
            ]

            for down in [1, 2, 3, 4]:

                for distance in DISTANCE_CATEGORIES:

                    key = (team, down, distance)

                    if key in situational_stats.index:

                        passes = situational_stats.loc[
                            key, "passes"
                        ]

                        plays = situational_stats.loc[
                            key, "plays"
                        ]

                    else:

                        passes = 0
                        plays = 0

                    situational_rate = (
                        passes + 20 * prior
                    ) / (plays + 20)

                    records.append({
                        "role": role,
                        "team": team,
                        "down": down,
                        "distance_category": distance,
                        "last_5_pass_rate": prior,
                        "situational_pass_rate":
                            situational_rate,
                        "samples": plays,
                        "data_through": data_through
                    })

    return pd.DataFrame(records)


# %% Dataset Validation

def validate_live_data(
    live_replay,
    frozen_replay,
    live_stats
):

    assert not live_replay.duplicated(
        ["game_id", "play_id"]
    ).any(), "Duplicate plays"

    assert live_replay.notna().all().all(), (
        "Missing replay values"
    )

    assert live_replay["actual_play"].isin(
        ["run", "pass"]
    ).all()

    # Verify frozen replay remains unchanged

    frozen_keys = frozen_replay[
        ["game_id", "play_id"]
    ]

    original_rows = frozen_keys.merge(
        live_replay,
        on=["game_id", "play_id"],
        how="left",
        validate="one_to_one"
    )

    pd.testing.assert_frame_equal(
        original_rows[
            frozen_replay.columns
        ].reset_index(drop=True),
        frozen_replay.reset_index(drop=True)
    )

    # Prevent loss of previously published games

    if LIVE_REPLAY_DATA_PATH.exists():

        previous_replay = pd.read_parquet(
            LIVE_REPLAY_DATA_PATH
        )

        assert set(
            previous_replay["game_id"]
        ).issubset(
            set(live_replay["game_id"])
        ), "Previously published games are missing"

    # Validate probabilities

    probability_columns = [
        "last_5_pass_rate",
        "situational_pass_rate"
    ]

    for column in probability_columns:

        assert live_stats[column].between(
            0, 1
        ).all()

    assert not live_stats.duplicated(
        [
            "role",
            "team",
            "down",
            "distance_category"
        ]
    ).any()

    assert live_stats.notna().all().all()

    print("LIVE DATA VALIDATION PASSED")


# %% Main Update Pipeline

def main():

    print("Updating NFL replay data...")

    historical_data = pd.read_parquet(
        HISTORICAL_DATA_PATH
    )

    frozen_test = pd.read_parquet(
        TEST_DATA_PATH
    )

    frozen_replay = pd.read_parquet(
        REPLAY_DATA_PATH
    )

    raw_columns = historical_data.columns.tolist()

    # Download games after the evaluation cutoff

    new_plays = load_new_games(
        raw_columns
    )

    print(
        "New-period raw plays:",
        len(new_plays)
    )

    print(
        "New-period games:",
        new_plays["game_id"].nunique()
    )

    # Combine historical, frozen and current data

    datasets = [
        historical_data,
        frozen_test[raw_columns]
    ]

    if not new_plays.empty:

        datasets.append(
            new_plays[raw_columns]
        )

    combined_data = pd.concat(
        datasets,
        ignore_index=True
    )

    combined_data["game_date"] = pd.to_datetime(
        combined_data["game_date"]
    )

    assert not combined_data.duplicated(
        ["game_id", "play_id"]
    ).any(), "Duplicate raw plays"

    # Reuse existing feature engineering

    engineered_data = build_features(
        combined_data
    )

    live_replay = build_live_replay(
        engineered_data,
        new_plays,
        frozen_replay
    )

    live_stats = build_live_team_stats(
        engineered_data
    )

    # Validate before writing any live data

    validate_live_data(
        live_replay,
        frozen_replay,
        live_stats
    )

    # Write temporary files first

    replay_tmp = LIVE_REPLAY_DATA_PATH.with_suffix(
        ".tmp"
    )

    stats_tmp = LIVE_HISTORICAL_STATS_PATH.with_suffix(
        ".tmp"
    )

    live_replay.to_parquet(
        replay_tmp,
        index=False
    )

    live_stats.to_csv(
        stats_tmp,
        index=False
    )

    replay_tmp.replace(
        LIVE_REPLAY_DATA_PATH
    )

    stats_tmp.replace(
        LIVE_HISTORICAL_STATS_PATH
    )

    print("\nUPDATE SUCCESSFUL")

    print(
        "Frozen replay plays:",
        len(frozen_replay)
    )

    print(
        "Live replay plays:",
        len(live_replay)
    )

    print(
        "Additional replay plays:",
        len(live_replay) - len(frozen_replay)
    )

    print(
        "Live replay games:",
        live_replay["game_id"].nunique()
    )

    print(
        "Data through:",
        live_stats["data_through"].max()
    )


if __name__ == "__main__":

    main()