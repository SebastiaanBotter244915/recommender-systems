"""ClickClock: an interactive demo of our recommender.

Pick a user and a model, and see the top-10 feed that model gives them, as a vertical feed of video cards.
The models are the ones from the notebooks (src/), trained once when the app starts.

Run it from this folder:   streamlit run app.py
"""
import base64
import html
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))     # make src/ importable
from src.data import load_all
from src.split import temporal_split, relevant_targets, is_relevant
from src.metrics import evaluate, ndcg_at_k
from src.baselines import PopularityBaseline
from src.model_a import ImplicitALS, Ranker, add_features, add_labels, category_cap
from src.model_b import DeepFMRecommender

K = 10
ALS_SETTINGS = {"factors": 16, "alpha": 1.0, "reg": 10.0}    # chosen on validation in notebook 03
DEEPFM_SETTINGS = {"dim": 16, "epochs": 13}                   # chosen on validation in notebook 04
MODELS = ["Model A · 3-stage pipeline", "Model B · DeepFM", "Popularity baseline"]

# Placeholder look per category: the data have no video files or titles, so every card gets an emoji, a
# colour gradient and a made-up title.
CATEGORY_STYLE = {
    "Comedy":        ("😂", "#F7B733", "#FC4A1A", ["POV: Monday morning", "When the group chat goes quiet",
                                                   "Trying not to laugh", "Office prank gone wrong"]),
    "Cooking":       ("🍳", "#F2994A", "#B03A2E", ["15-minute pasta", "One-pan dinner hack",
                                                   "Street food tour", "Perfect fluffy pancakes"]),
    "Dance":         ("💃", "#C471F5", "#C2185B", ["New choreo drop", "Learn this in 30 seconds",
                                                   "Dance battle finals", "Throwback routine"]),
    "Education":     ("📚", "#4FACFE", "#1F3B8C", ["Physics in 60 seconds", "Why is the sky blue?",
                                                   "Study tips that work", "History you never learned"]),
    "Entertainment": ("🎬", "#8E2DE2", "#3A0CA3", ["Behind the scenes", "Movie theory explained",
                                                   "Best moments this week", "Celebrity look-alikes"]),
    "Lifestyle":     ("🌿", "#56AB2F", "#1E5631", ["Morning routine", "Tiny apartment makeover",
                                                   "A day in my life", "Minimalist wardrobe tips"]),
    "Music":         ("🎵", "#FF5F6D", "#8E2443", ["Acoustic cover", "Making a beat from scratch",
                                                   "Live session", "Guess the song"]),
    "News":          ("📰", "#6A82A0", "#292E49", ["Today in 60 seconds", "What happened this week",
                                                   "The big story, explained", "Local news roundup"]),
    "Sports":        ("⚽", "#11998E", "#0B5345", ["Best goals of the week", "Training day",
                                                   "Last-minute winner", "Pro tips for beginners"]),
    "Technology":    ("💻", "#3A7BD5", "#16222A", ["Unboxing the new gadget", "3 apps you need",
                                                   "Build a PC in 60 seconds", "Is it worth the hype?"]),
    "Travel":        ("✈️", "#2193B0", "#0B3954", ["Hidden beach you must see", "48 hours in a new city",
                                                   "Budget travel hacks", "Sunrise hike"]),
}

st.set_page_config(page_title="ClickClock", page_icon="⏰", layout="wide")


# --------------------------------------------------------------------------------------------- models
@st.cache_resource(show_spinner="Training the models (about 20 seconds, only the first time)…")
def build_system():
    """Load the data and train every model exactly as in the notebooks. Runs once; Streamlit caches it."""
    users, videos, inter = load_all()
    video_category = videos.set_index("video_id")["category"].to_dict()
    split = temporal_split(inter)
    history = split.train                     # everything before the test period (fit + validation)
    valid_targets = relevant_targets(split.fit, split.valid)
    known_users = sorted(history["user_id"].unique())

    popularity = PopularityBaseline().fit(history)

    # Model A: the ranker learns fit -> validation, then stage 1 is retrained on all history (as in notebook 03).
    als_fit = ImplicitALS(**ALS_SETTINGS).fit(split.fit)
    ranker_rows = add_features(als_fit.candidates(list(valid_targets), 100), split.fit, video_category)
    ranker = Ranker().fit(add_labels(ranker_rows, valid_targets))
    als = ImplicitALS(**ALS_SETTINGS).fit(history)
    ranked = ranker.rank(add_features(als.candidates(known_users, 100), history, video_category))
    ranked_by_user = {u: rows.reset_index(drop=True) for u, rows in ranked.groupby("user_id", sort=False)}

    # Model B: DeepFM with the settings from notebook 04.
    deepfm = DeepFMRecommender(video_category, dim=DEEPFM_SETTINGS["dim"], seed=0)
    deepfm.fit(history, epochs=DEEPFM_SETTINGS["epochs"])

    # Engagement stats per video, counted from the interaction log before the cut-off (design choice 3).
    stats = history.groupby("video_id").agg(
        views=("interaction_id", "size"), likes=("liked", "sum"), shares=("shared", "sum"),
        comments=("commented", "sum"), completion=("completion_rate", "mean"))

    # What each user really watched (at least half) in the test period: shown as "watched later".
    watched_later = relevant_targets(history, split.test) | relevant_targets(history, split.test, cold=True)

    system = dict(users=users.set_index("user_id"), videos=videos.set_index("video_id"),
                  video_category=video_category, history=history, popularity=popularity,
                  ranked_by_user=ranked_by_user, deepfm=deepfm, stats=stats, watched_later=watched_later,
                  cutoff=split.valid_end)

    # Overall test scores per model (same evaluate() as the notebooks), for the side panel.
    test_targets = relevant_targets(history, split.test)
    system["scores"] = {
        (model, reorder): evaluate({u: [c["video"] for c in feed_for(system, model, u, reorder)]
                                    for u in test_targets}, test_targets, video_category, len(videos), K)[0]
        for model, reorder in [(MODELS[0], True), (MODELS[0], False), (MODELS[1], True), (MODELS[2], True)]
    }
    return system


def feed_for(system, model, user, reorder=True):
    """The top-10 feed for one user, as a list of {"video": id, "why": [reason, ...]}."""
    if user not in system["ranked_by_user"]:
        return popularity_feed(system, user, cold=True)       # no history: fall back to popularity (choice 4)
    if model == MODELS[0]:
        return model_a_feed(system, user, reorder)
    if model == MODELS[1]:
        return model_b_feed(system, user)
    return popularity_feed(system, user)


def popularity_feed(system, user, cold=False):
    pop = system["popularity"]
    rank_of = {v: i + 1 for i, v in enumerate(pop.ranking)}
    feed = []
    for video in pop.recommend([user], k=K)[user]:
        why = [f"🔥 {pop.popularity[video]} people watched at least half of it · #{rank_of[video]} most popular",
               "Same list for everyone (minus videos you've already seen)"]
        if cold:
            why.insert(0, "👋 New user: no history yet, so you get the most popular videos")
        feed.append({"video": video, "why": why})
    return feed


def model_a_feed(system, user, reorder):
    rows = system["ranked_by_user"][user]             # the user's 100 candidates, sorted by the ranker
    ranked = list(rows["video_id"])
    videos = category_cap(ranked, system["video_category"], 3, K) if reorder else ranked[:K]
    info = rows.set_index("video_id")
    feed = []
    for video in videos:
        r = info.loc[video]
        category = system["video_category"][video]
        ranker_position = ranked.index(video) + 1
        habit = (f"you give {category} {r['cat_view_share']:.0%} of your views, skip {r['cat_skip_rate']:.0%}"
                 if r["cat_view_share"] > 0 else f"{category} is new for you")
        why = [f"① Candidate #{int(r['als_rank'])} of 100: people with a taste like yours watched it",
               f"② Ranker: {r['p_relevant']:.0%} chance you watch at least half · {habit}"]
        if ranker_position > K:
            why.append(f"③ Moved up for variety from ranker position #{ranker_position}: higher-ranked videos "
                       "were skipped because their category already had 3 in the feed")
        feed.append({"video": video, "why": why})
    return feed


def model_b_feed(system, user):
    deepfm = system["deepfm"]
    logits = deepfm.scores(user)
    score_of = dict(zip(deepfm.video_ids, 1 / (1 + np.exp(-logits))))
    # The user x category part of the FM: which categories does the model think this user likes most?
    user_vec = deepfm.model.embeddings[0].weight[deepfm.user_index[user]].detach().numpy()
    affinity = deepfm.model.embeddings[2].weight.detach().numpy() @ user_vec
    category_rank = {deepfm.categories[i]: r + 1 for r, i in enumerate(np.argsort(-affinity))}
    feed = []
    for video in deepfm.recommend([user], k=K)[user]:
        category = system["video_category"][video]
        why = [f"🧠 DeepFM match score {score_of[video]:.2f} (0 = no match, 1 = perfect)",
               f"{category} is your #{category_rank[category]} category according to the model"]
        feed.append({"video": video, "why": why})
    return feed


# --------------------------------------------------------------------------------------------- HTML
CSS = """
<style>
.cc-logo {display:flex; align-items:center; gap:14px; margin-top:-8px;}
.cc-word {font-size:2.6rem; font-weight:800; letter-spacing:-0.04em; color:#F2F2F5; line-height:1;}
.cc-word span {color:#FFB547;}
.cc-tagline {color:#9A9AA6; font-size:0.95rem; margin:6px 0 0 2px;}
.cc-phone {width:380px; height:660px; margin:0 auto; border-radius:38px; border:10px solid #23232B;
           background:#000; overflow-y:auto; scroll-snap-type:y mandatory; scrollbar-width:none;
           box-shadow:0 24px 60px rgba(0,0,0,.55);}
.cc-phone::-webkit-scrollbar {display:none;}
.cc-card {position:relative; height:640px; scroll-snap-align:start; overflow:hidden; color:#fff;
          font-family:system-ui,-apple-system,"Segoe UI",sans-serif;}
.cc-visual {position:absolute; inset:0; display:flex; flex-direction:column; align-items:center;
            justify-content:center; padding-bottom:170px;}
.cc-emoji {font-size:110px; filter:drop-shadow(0 8px 18px rgba(0,0,0,.35));}
.cc-placeholder {margin-top:10px; font-size:11px; letter-spacing:.18em; text-transform:uppercase; opacity:.7;}
.cc-top {position:absolute; top:14px; left:14px; right:14px; display:flex; gap:6px; align-items:center;}
.cc-pill {background:rgba(0,0,0,.45); border-radius:999px; padding:4px 10px; font-size:12px; font-weight:600;}
.cc-hit {background:#FFB547; color:#111;}
.cc-dur {margin-left:auto;}
.cc-rail {position:absolute; right:12px; bottom:250px; display:flex; flex-direction:column; gap:14px;
          align-items:center; font-size:12px; font-weight:600;}
.cc-rail div {display:flex; flex-direction:column; align-items:center; gap:2px;}
.cc-rail b {width:42px; height:42px; border-radius:50%; background:rgba(0,0,0,.35); display:flex;
            align-items:center; justify-content:center; font-size:19px; font-weight:400;}
.cc-info {position:absolute; left:0; right:0; bottom:0; padding:60px 16px 18px 16px;
          background:linear-gradient(to top, rgba(0,0,0,.92) 55%, rgba(0,0,0,0));}
.cc-creator {font-weight:700; font-size:15px;}
.cc-title {font-size:15px; margin:4px 0 6px 0;}
.cc-tags {font-size:13px; color:#D9D9E0; margin-bottom:10px;}
.cc-chip {display:inline-block; border:1px solid rgba(255,255,255,.5); border-radius:6px; padding:1px 7px;
          margin-right:6px; font-size:12px;}
.cc-why {background:rgba(255,255,255,.10); border-left:3px solid #FFB547; border-radius:8px; padding:8px 10px;
         font-size:12.5px; line-height:1.45;}
.cc-why-head {font-size:11px; letter-spacing:.12em; text-transform:uppercase; color:#FFB547; margin-bottom:3px;}
.cc-bar {position:absolute; left:0; bottom:0; height:4px; background:#FFB547;}
.cc-panel {background:#17171D; border-radius:16px; padding:16px 18px; margin-bottom:14px; color:#E6E6EA;
           font-family:system-ui,-apple-system,"Segoe UI",sans-serif; font-size:14px; line-height:1.5;}
.cc-panel h4 {margin:0 0 8px 0; font-size:13px; letter-spacing:.12em; text-transform:uppercase; color:#9A9AA6;}
.cc-strip {display:flex; gap:5px; margin:6px 0 10px 0;}
.cc-sq {width:34px; height:34px; border-radius:8px; display:flex; align-items:center; justify-content:center;
        font-size:17px; position:relative;}
.cc-sq i {position:absolute; right:-3px; top:-5px; font-style:normal; font-size:11px; background:#FFB547;
          color:#111; border-radius:50%; width:15px; height:15px; display:flex; align-items:center;
          justify-content:center; font-weight:700;}
.cc-num {font-size:1.6rem; font-weight:800; color:#F2F2F5;}
.cc-muted {color:#9A9AA6; font-size:12.5px;}
.cc-catbar {display:flex; align-items:center; gap:8px; margin:3px 0; font-size:13px;}
.cc-catbar span.fill {height:8px; border-radius:4px; background:#FFB547;}
</style>
"""

CLOCK_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="46" height="46" viewBox="0 0 48 48">
<path d="M9 9 L15 4" stroke="#FFB547" stroke-width="4" stroke-linecap="round"/>
<path d="M39 9 L33 4" stroke="#FFB547" stroke-width="4" stroke-linecap="round"/>
<circle cx="24" cy="26" r="18" fill="none" stroke="#FFB547" stroke-width="4"/>
<path d="M24 26 L24 16" stroke="#F2F2F5" stroke-width="4" stroke-linecap="round"/>
<path d="M24 26 L31 30" stroke="#F2F2F5" stroke-width="4" stroke-linecap="round"/>
<circle cx="24" cy="26" r="2.6" fill="#FFB547"/></svg>"""
# Streamlit removes inline <svg> from st.html, so the clock is embedded as an image instead.
CLOCK_ICON = (f'<img alt="" width="46" height="46" '
              f'src="data:image/svg+xml;base64,{base64.b64encode(CLOCK_SVG.encode()).decode()}">')


def esc(text):
    return html.escape(str(text))


def card_html(system, position, item, show_hits, user):
    video = item["video"]
    meta = system["videos"].loc[video]
    emoji, colour_1, colour_2, titles = CATEGORY_STYLE[meta["category"]]
    number = int(video.split("_")[1])
    title = titles[number % len(titles)]
    s = system["stats"].loc[video] if video in system["stats"].index else None
    views, likes, shares, comments = ((0, 0, 0, 0) if s is None else
                                      (int(s["views"]), int(s["likes"]), int(s["shares"]), int(s["comments"])))
    completion = 0 if s is None else s["completion"]
    hit = show_hits and video in system["watched_later"].get(user, set())
    hashtags = " ".join(f"#{t.lower()}" for t in meta["hashtags"])
    why = "".join(f"<div>{esc(line)}</div>" for line in item["why"])
    return f"""
<div class="cc-card" style="background:linear-gradient(160deg, {colour_1}, {colour_2});">
  <div class="cc-visual"><div class="cc-emoji">{emoji}</div><div class="cc-placeholder">placeholder video</div></div>
  <div class="cc-top">
    <span class="cc-pill">#{position} for you</span>
    {'<span class="cc-pill cc-hit">✓ watched later</span>' if hit else ''}
    <span class="cc-pill cc-dur">{meta['video_length'] // 60}:{meta['video_length'] % 60:02d}</span>
  </div>
  <div class="cc-rail">
    <div><b>👁</b>{views}</div><div><b>♥</b>{likes}</div><div><b>💬</b>{comments}</div><div><b>↗</b>{shares}</div>
  </div>
  <div class="cc-info">
    <div class="cc-creator">@creator_{esc(meta['creator_id'].split('_')[1])}</div>
    <div class="cc-title">{esc(title)} <span style="opacity:.55;font-size:12px">· {esc(video)}</span></div>
    <div class="cc-tags"><span class="cc-chip">{esc(meta['category'])}</span>{esc(hashtags)}</div>
    <div class="cc-why"><div class="cc-why-head">Why you see this</div>{why}</div>
  </div>
  <div class="cc-bar" style="width:{completion:.0%};" title="average share watched"></div>
</div>"""


def glance_html(system, feed, show_hits, user, model, reorder):
    """Side panel: the category mix of this feed, how it scored for this user, and how the model works."""
    later = system["watched_later"].get(user, set())
    squares = ""
    for item in feed:
        emoji, c1, c2, _ = CATEGORY_STYLE[system["video_category"][item["video"]]]
        tick = "<i>✓</i>" if show_hits and item["video"] in later else ""
        squares += f'<div class="cc-sq" style="background:linear-gradient(160deg,{c1},{c2});">{emoji}{tick}</div>'
    videos = [item["video"] for item in feed]
    n_categories = len({system["video_category"][v] for v in videos})
    if not show_hits:
        # Hidden on purpose: lets the audience guess first, then reveal what the user really watched.
        result = '<span class="cc-muted">Switch on "Show what the user watched later" to see the hits.</span>'
    elif later:
        hits = len(set(videos) & later)
        result = (f'<span class="cc-num">{hits}</span> of 10 watched later &nbsp;·&nbsp; '
                  f'NDCG@10 for this user: <b>{ndcg_at_k(videos, later):.2f}</b>')
    else:
        result = '<span class="cc-muted">This user was not active in the test period, so there is nothing to check.</span>'
    scores = system["scores"][(model, reorder if model == MODELS[0] else True)]
    how = {
        MODELS[0]: "① <b>Implicit ALS</b> picks 100 candidates whose embedding matches yours. ② A <b>logistic-regression"
                   " ranker</b> scores each one on your engagement with its category. ③ The <b>diversity rule</b> allows"
                   " at most 3 videos per category" + (" (switched off now)." if not reorder else "."),
        MODELS[1]: "<b>DeepFM</b>, the model from the Monolith paper, gives the user, the video and its category an"
                   " embedding and scores every video in one step: a factorisation-machine part for pairs"
                   " (you × category) plus a small neural network.",
        MODELS[2]: "The videos that most people watched at least half of before the cut-off."
                   " <b>Everyone gets the same list</b>, minus what they have already seen.",
    }[model]
    return f"""
<div class="cc-panel"><h4>This feed at a glance</h4>
  <div class="cc-strip">{squares}</div>
  <div>{n_categories} {'category' if n_categories == 1 else 'different categories'} &nbsp;·&nbsp; {result}</div>
</div>
<div class="cc-panel"><h4>How this model works</h4>{how}
  <div class="cc-muted" style="margin-top:8px">On all 280 test users: NDCG@10 {scores['NDCG@10']:.3f} ·
  Recall@10 {scores['Recall@10']:.3f} · Diversity@10 {scores['Diversity@10']:.2f} · Coverage {scores['Coverage']:.0%}</div>
</div>"""


def profile_html(system, user):
    """Sidebar: who the user is and what they watched before the cut-off."""
    person = system["users"].loc[user]
    h = system["history"][system["history"]["user_id"] == user]
    header = (f"<div class='cc-muted'>{esc(person['gender'])} · {person['age']} · {esc(person['country'])}"
              f" · {esc(person['activity_level'])} activity</div>")
    if h.empty:
        return f"<div class='cc-panel'><h4>History</h4>{header}<div>No history before the cut-off: a new user.</div></div>"
    shares = h["video_id"].map(system["video_category"]).value_counts(normalize=True).head(5)
    bars = "".join(f"<div class='cc-catbar'>{CATEGORY_STYLE[c][0]} <span style='width:90px'>{esc(c)}</span>"
                   f"<span class='fill' style='width:{share * 120:.0f}px'></span> {share:.0%}</div>"
                   for c, share in shares.items())
    recent = h.sort_values("interaction_timestamp").tail(5).iloc[::-1]
    recent_rows = "".join(
        f"<div style='margin:3px 0; font-size:13px'>{CATEGORY_STYLE[system['video_category'][r.video_id]][0]} "
        f"{esc(r.video_id)} <span class='cc-muted'>· watched {r.completion_rate:.0%}"
        f"{' (skip)' if r.interaction_type == 'skip' else ''}</span></div>"
        for r in recent.itertuples())
    relevant = h[is_relevant(h)]["video_id"].nunique()
    return f"""
<div class="cc-panel"><h4>History before the cut-off</h4>{header}
  <div style="margin:6px 0 8px 0"><b>{h['video_id'].nunique()}</b> videos watched · <b>{relevant}</b> at least half</div>
  <div class="cc-muted">Top categories</div>{bars}
  <div class="cc-muted" style="margin-top:8px">Most recent</div>{recent_rows}
</div>"""


# --------------------------------------------------------------------------------------------- page
system = build_system()

st.html(CSS + f"""
<div class="cc-logo">{CLOCK_ICON}<div class="cc-word">Click<span>Clock</span></div></div>
<div class="cc-tagline">A TikTok-style feed demo · recommendations from our models, on synthetic data</div>""")

all_users = list(system["users"].index)
watch_counts = system["history"].groupby("user_id")["video_id"].nunique()
if "user" not in st.session_state:
    st.session_state["user"] = "u_00005"      # a good first example: the diversity rule clearly changes the feed
with st.sidebar:
    st.header("Controls")
    if st.button("🎲 Random user", width="stretch"):
        st.session_state["user"] = str(np.random.default_rng().choice(all_users))
    user = st.selectbox(
        "User", all_users, key="user",
        format_func=lambda u: f"{u} · {watch_counts[u]} videos watched" if u in watch_counts else f"{u} · new user")
    model = st.radio("Model", MODELS)
    reorder = st.toggle("Diversity rule (max 3 per category)", value=True, disabled=model != MODELS[0],
                        help="Stage 3 of Model A. Switch it off to see the feed before reordering.")
    show_hits = st.toggle("Show what the user watched later", value=True,
                          help="Marks videos this user watched at least half of in the test period (after 16 Oct 2025).")
    st.html(CSS + profile_html(system, user))

feed = feed_for(system, model, user, reorder)
left, right = st.columns([1.15, 1], gap="large")
with left:
    st.html(CSS + '<div class="cc-phone">'
            + "".join(card_html(system, i + 1, item, show_hits, user) for i, item in enumerate(feed)) + "</div>")
    st.caption("Scroll inside the phone to move through the 10 videos.")
with right:
    st.html(CSS + glance_html(system, feed, show_hits, user, model, reorder))
    st.caption(f"Synthetic data. Titles and visuals are placeholders: the dataset has no titles or video files. "
               f"Stats on the cards are counted from interactions before the cut-off "
               f"({system['cutoff']:%d %b %Y}); the bar at the bottom of a card is its average share watched.")
