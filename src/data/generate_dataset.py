"""
Fraud Risk Engine
-----------------
Reproducible transaction dataset generator.

The simulator logic is based directly on the
Fraud Detection Handbook simulator:

https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook

We keep the generation parameters under our control so that
the resulting dataset can be reproduced exactly.
"""

from pathlib import Path
import datetime
import json
import random
import time

import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"


# ============================================================
# DATASET CONFIGURATION
# ============================================================

N_CUSTOMERS = 2_000
N_TERMINALS = 5_000
NB_DAYS = 30

START_DATE = "2018-04-01"
RADIUS = 5

CUSTOMER_RANDOM_STATE = 0
TERMINAL_RANDOM_STATE = 1


# ============================================================
# CUSTOMER PROFILES
# ============================================================

def generate_customer_profiles_table(
    n_customers: int,
    random_state: int = 0
) -> pd.DataFrame:

    np.random.seed(random_state)

    customer_id_properties = []

    for customer_id in range(n_customers):

        x_customer_id = np.random.uniform(0, 100)
        y_customer_id = np.random.uniform(0, 100)

        mean_amount = np.random.uniform(5, 100)
        std_amount = mean_amount / 2

        mean_nb_tx_per_day = np.random.uniform(0, 4)

        customer_id_properties.append(
            [
                customer_id,
                x_customer_id,
                y_customer_id,
                mean_amount,
                std_amount,
                mean_nb_tx_per_day,
            ]
        )

    return pd.DataFrame(
        customer_id_properties,
        columns=[
            "CUSTOMER_ID",
            "x_customer_id",
            "y_customer_id",
            "mean_amount",
            "std_amount",
            "mean_nb_tx_per_day",
        ],
    )


# ============================================================
# TERMINAL PROFILES
# ============================================================

def generate_terminal_profiles_table(
    n_terminals: int,
    random_state: int = 0
) -> pd.DataFrame:

    np.random.seed(random_state)

    terminal_id_properties = []

    for terminal_id in range(n_terminals):

        x_terminal_id = np.random.uniform(0, 100)
        y_terminal_id = np.random.uniform(0, 100)

        terminal_id_properties.append(
            [
                terminal_id,
                x_terminal_id,
                y_terminal_id,
            ]
        )

    return pd.DataFrame(
        terminal_id_properties,
        columns=[
            "TERMINAL_ID",
            "x_terminal_id",
            "y_terminal_id",
        ],
    )


# ============================================================
# CUSTOMER → TERMINAL ASSOCIATION
# ============================================================

def get_list_terminals_within_radius(
    customer_profile: pd.Series,
    x_y_terminals: np.ndarray,
    r: float,
) -> list:

    x_y_customer = customer_profile[
        ["x_customer_id", "y_customer_id"]
    ].values.astype(float)

    squared_diff_x_y = np.square(
        x_y_customer - x_y_terminals
    )

    dist_x_y = np.sqrt(
        np.sum(squared_diff_x_y, axis=1)
    )

    available_terminals = list(
        np.where(dist_x_y < r)[0]
    )

    return available_terminals


# ============================================================
# TRANSACTION GENERATION
# ============================================================

def generate_transactions_table(
    customer_profile: pd.Series,
    start_date: str = "2018-04-01",
    nb_days: int = 10,
) -> pd.DataFrame:

    customer_transactions = []

    customer_id = int(customer_profile["CUSTOMER_ID"])

    random.seed(customer_id)
    np.random.seed(customer_id)

    for day in range(nb_days):

        nb_tx = np.random.poisson(
            customer_profile["mean_nb_tx_per_day"]
        )

        if nb_tx > 0:

            for _ in range(nb_tx):

                time_tx = int(
                    np.random.normal(
                        86400 / 2,
                        20000
                    )
                )

                if 0 < time_tx < 86400:

                    amount = np.random.normal(
                        customer_profile["mean_amount"],
                        customer_profile["std_amount"],
                    )

                    if amount < 0:
                        amount = np.random.uniform(
                            0,
                            customer_profile["mean_amount"] * 2,
                        )

                    amount = np.round(
                        amount,
                        decimals=2
                    )

                    if len(
                        customer_profile["available_terminals"]
                    ) > 0:

                        terminal_id = random.choice(
                            customer_profile["available_terminals"]
                        )

                        customer_transactions.append(
                            [
                                time_tx + day * 86400,
                                day,
                                customer_id,
                                terminal_id,
                                amount,
                            ]
                        )

    customer_transactions = pd.DataFrame(
        customer_transactions,
        columns=[
            "TX_TIME_SECONDS",
            "TX_TIME_DAYS",
            "CUSTOMER_ID",
            "TERMINAL_ID",
            "TX_AMOUNT",
        ],
    )

    if len(customer_transactions) > 0:

        customer_transactions["TX_DATETIME"] = (
            pd.to_datetime(
                customer_transactions["TX_TIME_SECONDS"],
                unit="s",
                origin=start_date,
            )
        )

        customer_transactions = customer_transactions[
            [
                "TX_DATETIME",
                "CUSTOMER_ID",
                "TERMINAL_ID",
                "TX_AMOUNT",
                "TX_TIME_SECONDS",
                "TX_TIME_DAYS",
            ]
        ]

    return customer_transactions


# ============================================================
# DATASET GENERATION
# ============================================================

def generate_dataset():

    print("=" * 70)
    print("FRAUD RISK ENGINE - DATASET GENERATION")
    print("=" * 70)

    print()
    print("Configuration:")
    print(f"  Customers       : {N_CUSTOMERS:,}")
    print(f"  Terminals       : {N_TERMINALS:,}")
    print(f"  Days            : {NB_DAYS}")
    print(f"  Start date      : {START_DATE}")
    print(f"  Radius          : {RADIUS}")
    print(f"  Customer seed   : {CUSTOMER_RANDOM_STATE}")
    print(f"  Terminal seed   : {TERMINAL_RANDOM_STATE}")
    print()

    # --------------------------------------------------------
    # 1. Customer profiles
    # --------------------------------------------------------

    start_time = time.time()

    customer_profiles = generate_customer_profiles_table(
        N_CUSTOMERS,
        random_state=CUSTOMER_RANDOM_STATE,
    )

    print(
        f"Customer profiles generated "
        f"in {time.time() - start_time:.2f}s"
    )

    # --------------------------------------------------------
    # 2. Terminal profiles
    # --------------------------------------------------------

    start_time = time.time()

    terminal_profiles = generate_terminal_profiles_table(
        N_TERMINALS,
        random_state=TERMINAL_RANDOM_STATE,
    )

    print(
        f"Terminal profiles generated "
        f"in {time.time() - start_time:.2f}s"
    )

    # --------------------------------------------------------
    # 3. Associate terminals with customers
    # --------------------------------------------------------

    start_time = time.time()

    x_y_terminals = terminal_profiles[
        [
            "x_terminal_id",
            "y_terminal_id",
        ]
    ].values.astype(float)

    customer_profiles[
        "available_terminals"
    ] = customer_profiles.apply(
        lambda x: get_list_terminals_within_radius(
            x,
            x_y_terminals=x_y_terminals,
            r=RADIUS,
        ),
        axis=1,
    )

    customer_profiles[
        "nb_terminals"
    ] = customer_profiles[
        "available_terminals"
    ].apply(len)

    print(
        f"Customer-terminal associations generated "
        f"in {time.time() - start_time:.2f}s"
    )

    print(
        f"Average terminals/customer: "
        f"{customer_profiles['nb_terminals'].mean():.2f}"
    )

    # --------------------------------------------------------
    # 4. Generate transactions
    # --------------------------------------------------------

    start_time = time.time()

    customer_transactions = [
        generate_transactions_table(
            customer_profile,
            start_date=START_DATE,
            nb_days=NB_DAYS,
        )
        for _, customer_profile in customer_profiles.iterrows()
    ]
    transactions_df = pd.concat(
        customer_transactions,
        ignore_index=True,
    )

    print(
        f"Transactions generated "
        f"in {time.time() - start_time:.2f}s"
    )

    # --------------------------------------------------------
    # 5. Sort chronologically
    # --------------------------------------------------------

    transactions_df = transactions_df.sort_values(
        "TX_DATETIME"
    )

    transactions_df.reset_index(
        inplace=True,
        drop=True
    )

    transactions_df.reset_index(
        inplace=True
    )

    transactions_df.rename(
        columns={
            "index": "TRANSACTION_ID"
        },
        inplace=True,
    )

    print(
        f"Total transactions: "
        f"{len(transactions_df):,}"
    )

    # --------------------------------------------------------
    # 6. Add fraud scenarios
    # --------------------------------------------------------

    transactions_df = add_frauds(
        customer_profiles,
        terminal_profiles,
        transactions_df,
    )

    return (
        customer_profiles,
        terminal_profiles,
        transactions_df,
    )


# ============================================================
# FRAUD SCENARIOS
# ============================================================

def add_frauds(
    customer_profiles: pd.DataFrame,
    terminal_profiles: pd.DataFrame,
    transactions_df: pd.DataFrame,
) -> pd.DataFrame:

    # --------------------------------------------------------
    # Default: legitimate
    # --------------------------------------------------------

    transactions_df["TX_FRAUD"] = 0
    transactions_df["TX_FRAUD_SCENARIO"] = 0

    # --------------------------------------------------------
    # Scenario 1
    #
    # Amount > 220 → fraud
    # --------------------------------------------------------

    transactions_df.loc[
        transactions_df.TX_AMOUNT > 220,
        "TX_FRAUD",
    ] = 1

    transactions_df.loc[
        transactions_df.TX_AMOUNT > 220,
        "TX_FRAUD_SCENARIO",
    ] = 1

    nb_frauds_scenario_1 = (
        transactions_df.TX_FRAUD.sum()
    )

    print(
        "Frauds from scenario 1: "
        f"{nb_frauds_scenario_1:,}"
    )

    # --------------------------------------------------------
    # Scenario 2
    #
    # Two terminals are compromised each day.
    # Transactions on them for 28 days are fraudulent.
    # --------------------------------------------------------

    for day in range(
        int(transactions_df.TX_TIME_DAYS.max())
    ):

        compromised_terminals = (
            terminal_profiles.TERMINAL_ID
            .sample(
                n=2,
                random_state=day
            )
        )

        compromised_transactions = transactions_df[
            (transactions_df.TX_TIME_DAYS >= day)
            &
            (transactions_df.TX_TIME_DAYS < day + 28)
            &
            (
                transactions_df.TERMINAL_ID.isin(
                    compromised_terminals
                )
            )
        ]

        transactions_df.loc[
            compromised_transactions.index,
            "TX_FRAUD",
        ] = 1

        transactions_df.loc[
            compromised_transactions.index,
            "TX_FRAUD_SCENARIO",
        ] = 2

    nb_frauds_scenario_2 = (
        transactions_df.TX_FRAUD.sum()
        - nb_frauds_scenario_1
    )

    print(
        "Frauds from scenario 2: "
        f"{nb_frauds_scenario_2:,}"
    )

    # --------------------------------------------------------
    # Scenario 3
    #
    # Three customers are compromised each day.
    # 1/3 of their transactions for 14 days
    # are multiplied by 5 and marked fraudulent.
    # --------------------------------------------------------

    for day in range(
        int(transactions_df.TX_TIME_DAYS.max())
    ):

        compromised_customers = (
            customer_profiles.CUSTOMER_ID
            .sample(
                n=3,
                random_state=day
            )
            .values
        )

        compromised_transactions = transactions_df[
            (transactions_df.TX_TIME_DAYS >= day)
            &
            (transactions_df.TX_TIME_DAYS < day + 14)
            &
            (
                transactions_df.CUSTOMER_ID.isin(
                    compromised_customers
                )
            )
        ]

        nb_compromised_transactions = len(
            compromised_transactions
        )

        random.seed(day)

        k = int(
            nb_compromised_transactions / 3
        )

        if k > 0:

            index_frauds = random.sample(
                list(
                    compromised_transactions.index.values
                ),
                k=k,
            )

            transactions_df.loc[
                index_frauds,
                "TX_AMOUNT",
            ] *= 5

            transactions_df.loc[
                index_frauds,
                "TX_FRAUD",
            ] = 1

            transactions_df.loc[
                index_frauds,
                "TX_FRAUD_SCENARIO",
            ] = 3

    nb_frauds_scenario_3 = (
        transactions_df.TX_FRAUD.sum()
        - nb_frauds_scenario_2
        - nb_frauds_scenario_1
    )

    print(
        "Frauds from scenario 3: "
        f"{nb_frauds_scenario_3:,}"
    )

    return transactions_df


# ============================================================
# SAVE DATA + METADATA
# ============================================================

def save_dataset(
    customer_profiles: pd.DataFrame,
    terminal_profiles: pd.DataFrame,
    transactions_df: pd.DataFrame,
) -> None:

    RAW_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Remove Python list column before saving customer profiles.
    customer_profiles_to_save = customer_profiles.copy()

    customer_profiles_to_save[
        "available_terminals"
    ] = customer_profiles_to_save[
        "available_terminals"
    ].apply(
        lambda x: ",".join(
            map(str, x)
        )
    )

    customer_profiles_to_save.to_csv(
        RAW_DATA_DIR / "customer_profiles.csv",
        index=False,
    )

    terminal_profiles.to_csv(
        RAW_DATA_DIR / "terminal_profiles.csv",
        index=False,
    )

    transactions_df.to_csv(
        RAW_DATA_DIR / "transactions.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    metadata = {
        "dataset_name": "fraud-risk-engine-simulated",
        "dataset_version": "0.1.0",
        "source": "Fraud Detection Handbook simulator",
        "source_repository": (
            "https://github.com/"
            "Fraud-Detection-Handbook/"
            "fraud-detection-handbook"
        ),
        "customers": N_CUSTOMERS,
        "terminals": N_TERMINALS,
        "days": NB_DAYS,
        "start_date": START_DATE,
        "radius": RADIUS,
        "customer_random_state": CUSTOMER_RANDOM_STATE,
        "terminal_random_state": TERMINAL_RANDOM_STATE,
        "transaction_count": int(
            len(transactions_df)
        ),
        "fraud_count": int(
            transactions_df.TX_FRAUD.sum()
        ),
        "fraud_rate": float(
            transactions_df.TX_FRAUD.mean()
        ),
        "generated_at_utc": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
    }

    with open(
        METADATA_DIR / "dataset_metadata.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            metadata,
            f,
            indent=4,
        )

    print()
    print("=" * 70)
    print("DATASET SAVED")
    print("=" * 70)

    print(
        f"Transactions : {metadata['transaction_count']:,}"
    )

    print(
        f"Fraud       : {metadata['fraud_count']:,}"
    )

    print(
        f"Fraud rate   : "
        f"{metadata['fraud_rate'] * 100:.3f}%"
    )

    print()
    print(
        f"Raw data     : {RAW_DATA_DIR}"
    )

    print(
        f"Metadata     : {METADATA_DIR}"
    )



if __name__ == "__main__":

    (
        customer_profiles,
        terminal_profiles,
        transactions_df,
    ) = generate_dataset()

    save_dataset(
        customer_profiles,
        terminal_profiles,
        transactions_df,
    )