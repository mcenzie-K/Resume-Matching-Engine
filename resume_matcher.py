import math

# ── SKILL ALIASES ────────────────────────────────────────────────────────────
SKILL_ALIASES = {
    "python": "python", "pyhton": "python",
    "java": "java",
    "javascript": "javascript", "javascrpit": "javascript", "js": "javascript",
    "typescript": "typescript", "typescrpit": "typescript",
    "c++": "cpp", "cpp": "cpp",
    "r": "r", "kotlin": "kotlin",
    "machinelearning": "machine_learning", "machine learning": "machine_learning",
    "ml": "machine_learning", "sklearn": "machine_learning",
    "deeplearning": "deep_learning", "deep learning": "deep_learning", "deep-learning": "deep_learning",
    "tensorflow": "tensorflow", "pytorch": "pytorch", "keras": "keras",
    "nlp": "nlp", "bert": "bert", "xgboost": "xgboost",
    "feature engineering": "feature_engineering",
    "statistics": "statistics", "stats": "statistics",
    "regression": "regression", "clustering": "clustering",
    "data-viz": "data_visualization", "data visualization": "data_visualization",
    "data viz": "data_visualization", "matplotlib": "data_visualization",
    "tableau": "data_visualization", "power-bi": "data_visualization",
    "power bi": "data_visualization", "powerbi": "data_visualization",
    "pandas": "pandas", "numpy": "numpy",
    "react": "react", "reacts": "react", "reactjs": "react",
    "vue": "vue", "vue.js": "vue", "vuejs": "vue",
    "redux": "redux", "tailwind": "tailwind",
    "html/css": "html_css", "html css": "html_css", "html": "html_css", "css": "html_css",
    "jest": "jest", "graphql": "graphql",
    "node.js": "nodejs", "nodejs": "nodejs", "node js": "nodejs",
    "flask": "flask",
    "spring boot": "spring_boot", "springboot": "spring_boot",
    "rest api": "rest_api", "rest": "rest_api", "restapi": "rest_api",
    "microservices": "microservices",
    "sql": "sql", "mysql": "mysql", "mysq": "mysql",
    "postgresql": "postgresql", "postgres": "postgresql",
    "mongodb": "mongodb", "redis": "redis",
    "docker": "docker",
    "kubernetes": "kubernetes", "kubernates": "kubernetes", "k8s": "kubernetes",
    "ci/cd": "ci_cd", "cicd": "ci_cd", "ci cd": "ci_cd",
    "aws": "aws", "android": "android", "firebase": "firebase",
    "algorithms": "algorithms", "algoritms": "algorithms",
    "data structure": "data_structures", "data structures": "data_structures",
    "competitive programming": "competitive_programming",
    "ui/ux": "ui_ux", "ui ux": "ui_ux", "figma": "figma",
}

# multi-word keys matched first (longest first)
MULTI_WORD = sorted([k for k in SKILL_ALIASES if ' ' in k], key=lambda x: -len(x))

# ── RESUME DATA ──────────────────────────────────────────────────────────────
RESUMES = {
    "Arjun Sharma":    "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning",
    "Priya Nair":      "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS",
    "Rahul Gupta":     "Java, Spring Boot, MySql, Microservices, Docker, kubernates",
    "Sneha Patel":     "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib",
    "Vikram Singh":    "C++, Algoritms, Data Structure, competitive programming, python",
    "Ananya Krishnan": "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD",
    "Karan Mehta":     "Python, Sklearn, XGboost, feature engineering, SQL, tableau",
    "Deepika Rao":     "Java, Android, Kotlin, Firebase, REST, UI/UX, figma",
    "Aditya Kumar":    "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest",
    "Meera Iyer":      "python, R, statistics, ML, regression, clustering, Power-BI",
}

# JD skills (already canonical)
JDS = {
    "JD-1 — Kakao (ML Engineer)":
        {"python","machine_learning","deep_learning","tensorflow","pytorch","sql",
         "data_visualization","nlp","bert","feature_engineering","statistics"},
    "JD-2 — Naver (Backend Engineer)":
        {"java","spring_boot","mysql","postgresql","microservices","docker",
         "kubernetes","rest_api","ci_cd","redis"},
    "JD-3 — Line (Frontend Engineer)":
        {"javascript","react","vue","typescript","rest_api","html_css",
         "nodejs","graphql","redux","jest","aws"},
}

# ── STEP 1: NORMALIZE ────────────────────────────────────────────────────────
def normalize(raw):
    tokens = [t.strip().lower() for t in raw.split(',')]
    skills = []
    for token in tokens:
        matched = False
        for phrase in MULTI_WORD:          # multi-word first
            if token == phrase:
                skills.append(SKILL_ALIASES[phrase])
                matched = True
                break
        if not matched and token in SKILL_ALIASES:
            skills.append(SKILL_ALIASES[token])
        # else: discard
    # deduplicate
    seen, out = set(), []
    for s in skills:
        if s not in seen:
            seen.add(s); out.append(s)
    return out

normalized = {name: normalize(raw) for name, raw in RESUMES.items()}

# ── STEP 2: VOCABULARY ───────────────────────────────────────────────────────
vocab = sorted({skill for skills in normalized.values() for skill in skills})

# ── STEP 3: TF-IDF ──────────────────────────────────────────────────────────
N = 10
df = {skill: sum(1 for s in normalized.values() if skill in s) for skill in vocab}

def tfidf_vector(skills):
    n = len(skills)
    return [
        (1/n) * math.log(N / df[skill]) if skill in skills else 0.0
        for skill in vocab
    ]

tfidf = {name: tfidf_vector(skills) for name, skills in normalized.items()}

# ── STEP 4: JD BINARY VECTORS ────────────────────────────────────────────────
def jd_vector(jd_skills):
    return [1.0 if skill in jd_skills else 0.0 for skill in vocab]

# ── STEP 5: COSINE SIMILARITY & RANKING ─────────────────────────────────────
def cosine(a, b):
    dot   = sum(x*y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x*x for x in a))
    norm_b = math.sqrt(sum(x*x for x in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

for jd_name, jd_skills in JDS.items():
    jd_vec = jd_vector(jd_skills)
    scores = sorted(
        [(name, cosine(vec, jd_vec)) for name, vec in tfidf.items()],
        key=lambda x: (-x[1], x[0])        
    )
    print(jd_name)
    print(", ".join(f"{n}({s:.2f})" for n, s in scores[:3]))
    print()
