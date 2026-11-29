"""Purchase and product context for fixed candidate pools."""

import json
from collections import Counter

import numpy as np

from baseline import NUM_ITEMS, NUM_USERS


PURCHASE_FEATURES = ("user_verified_share", "item_verified_count", "item_verified_share")
METADATA_FEATURES = ("category_history_share", "subcategory_history_share", "store_history_share",
                     "item_log_price", "log_price_distance")
JOINT_FEATURES = ("verified_category_history_share",)


class RankerContext:
    def __init__(self, data_dir, train, pairs, support):
        from ordering_artifact import interaction_signals

        signals, _ = interaction_signals(data_dir, train, pairs)
        verified = signals["verified_purchase"].astype(bool)
        self.item_verified = np.bincount(pairs[verified, 1], minlength=NUM_ITEMS)
        self.user_verified = np.bincount(pairs[verified, 0], minlength=NUM_USERS)
        self.item_verified_share = self.item_verified / np.maximum(support, 1)
        self.verified_history = [set() for _ in range(NUM_USERS)]
        for user, item in pairs[verified]:
            self.verified_history[user].add(item)
        self.train = train
        self.category = [None] * NUM_ITEMS
        self.subcategory = [None] * NUM_ITEMS
        self.store = [None] * NUM_ITEMS
        self.log_price = np.full(NUM_ITEMS, np.nan, dtype=np.float32)
        with (data_dir / "item_meta.jsonl").open(encoding="utf-8") as source:
            for line in source:
                item = json.loads(line)
                index = item["item_id"]
                parts = tuple(part.strip().casefold() for part in item.get("categories") or [] if part.strip())
                self.category[index] = parts[:3] if len(parts) >= 3 else None
                self.subcategory[index] = parts[:4] if len(parts) >= 4 else None
                store = str(item.get("store") or "").strip().casefold()
                self.store[index] = store or None
                try:
                    price = float(item.get("price"))
                except (TypeError, ValueError):
                    continue
                if np.isfinite(price) and price >= 0:
                    self.log_price[index] = np.log1p(price)

    @staticmethod
    def affinity(field, history, candidates):
        counts = Counter(field[item] for item in history if field[item] is not None)
        size = max(len(history), 1)
        return np.fromiter((counts[field[item]] / size for item in candidates), dtype=np.float32,
                           count=len(candidates))

    def features(self, user, candidates):
        history = list(self.train[user])
        verified = self.verified_history[user]
        history_prices = self.log_price[history]
        known_prices = history_prices[np.isfinite(history_prices)]
        median_price = np.median(known_prices) if len(known_prices) else np.nan
        price = self.log_price[candidates]
        return np.column_stack((
            np.full(len(candidates), self.user_verified[user] / max(len(history), 1), dtype=np.float32),
            self.item_verified[candidates], self.item_verified_share[candidates],
            self.affinity(self.category, history, candidates),
            self.affinity(self.subcategory, history, candidates),
            self.affinity(self.store, history, candidates),
            price, np.abs(price - median_price),
            self.affinity(self.category, verified, candidates),
        )).astype(np.float32)
