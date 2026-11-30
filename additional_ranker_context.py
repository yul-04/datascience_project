"""Features for fields absent from the established CatBoost recipe."""

import json
from collections import Counter

import numpy as np

from baseline import NUM_ITEMS, NUM_USERS
from content_hybrid import TITLE_WORD, binary_interactions, normalize_rows
from review_tfidf import document_features, review_features


FIELD_GROUPS = {
    "extra_text": ("review_title_similarity", "item_details_similarity"),
    "helpful_votes": ("item_mean_log_helpful", "item_helpful_share", "user_mean_log_helpful", "helpful_profile_delta"),
    "catalog_summary": ("main_category_history_share", "catalog_average_rating", "catalog_log_rating_number"),
}


def finite_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return np.nan
    return number if np.isfinite(number) and number >= 0 else np.nan


class CatalogRankerContext:
    def __init__(self, base, data_dir, train, documents=None, main_category_only=False):
        self.base = base
        self.train = train
        self.main_category_only = main_category_only
        self.category = [None] * NUM_ITEMS
        self.average = np.full(NUM_ITEMS, np.nan, dtype=np.float32)
        self.log_count = self.average.copy()
        with (data_dir / "item_meta.jsonl").open(encoding="utf-8-sig") as source:
            for line in source:
                row = json.loads(line)
                item = int(row["item_id"])
                category = str(row.get("main_category") or "").strip().casefold()
                self.category[item] = category or None
                if not main_category_only:
                    self.average[item] = finite_number(row.get("average_rating"))
                    self.log_count[item] = np.log1p(finite_number(row.get("rating_number")))
                if documents is not None:
                    details = json.dumps(row.get("details") or {}, ensure_ascii=False).casefold()
                    documents[item].update(word for word in TITLE_WORD.findall(details) if len(word) >= 2)

    def catalog_columns(self, user, items):
        affinity = self.base.affinity(self.category, self.train[user], items)
        if self.main_category_only:
            return (affinity,)
        return (affinity, self.average[items], self.log_count[items])

    def features(self, user, items):
        return np.column_stack((self.base.features(user, items), *self.catalog_columns(user, items))).astype(np.float32)


class AdditionalRankerContext(CatalogRankerContext):
    def __init__(self, base, data_dir, train, pairs):
        documents = [Counter() for _ in range(NUM_ITEMS)]
        super().__init__(base, data_dir, train, documents)
        title_features, _, _ = review_features(data_dir / "train_reviews.jsonl", train, field="title")
        history = binary_interactions(pairs)
        self.text = [(normalize_rows(history @ matrix), matrix) for matrix in
                     (title_features, document_features(documents))]
        item_log = np.zeros(NUM_ITEMS)
        item_positive = np.zeros(NUM_ITEMS)
        item_count = np.zeros(NUM_ITEMS)
        user_log = np.zeros(NUM_USERS)
        user_count = np.zeros(NUM_USERS)
        with (data_dir / "train_reviews.jsonl").open(encoding="utf-8-sig") as source:
            for line in source:
                row = json.loads(line)
                user, item = int(row["user_id"]), int(row["item_id"])
                if item not in train[user]:
                    continue
                votes = finite_number(row.get("helpful_vote"))
                if np.isfinite(votes):
                    value = np.log1p(votes)
                    item_log[item] += value
                    item_positive[item] += votes > 0
                    item_count[item] += 1
                    user_log[user] += value
                    user_count[user] += 1
        self.item_helpful = item_log / np.where(item_count > 0, item_count, np.nan)
        self.item_positive = item_positive / np.where(item_count > 0, item_count, np.nan)
        self.user_helpful = user_log / np.where(user_count > 0, user_count, np.nan)

    def features(self, user, items):
        text = [(profile[user] @ matrix[items].T).toarray().ravel() for profile, matrix in self.text]
        user_helpful = self.user_helpful[user]
        return np.column_stack((
            self.base.features(user, items), *text,
            self.item_helpful[items], self.item_positive[items], np.full(len(items), user_helpful),
            np.abs(self.item_helpful[items] - user_helpful),
            *self.catalog_columns(user, items),
        )).astype(np.float32)
