┌─────────────────────────────────────────────────────────────┐
│  BUSINESS PROBLEM (one, shared)                             │
│  e.g. "Predict customer churn AND give managers a dashboard │
│        to act on it"                                        │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  DATA LAYER (shared)                                        │
│  • Raw data → SQLite/PostgreSQL database                    │
│  • SQL for cleaning, joins, aggregations                    │
│  • Python for deeper wrangling + feature engineering        │
└─────────────────────────────────────────────────────────────┘
                            │
              ┌─────────────┴─────────────┐
              ▼                           ▼
┌──────────────────────────┐   ┌──────────────────────────┐
│  TRACK A: ANALYTICS      │   │  TRACK B: DATA SCIENCE   │
│  (Case Study 2 spine)    │   │  (Case Study 1 layer)    │
│                          │   │                          │
│  • SQL analysis          │   │  • Preprocessing         │
│  • KPIs & metrics        │   │  • 3+ ML models          │
│  • Tableau dashboard     │   │  • Hyperparameter tuning │
│  • Business insights     │   │  • Evaluation metrics    │
└──────────────────────────┘   └──────────────────────────┘
              │                           │
              └─────────────┬─────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  PRESENTATION (one story, two acts)                         │
│  Act 1: "What happened?" (dashboard)                        │
│  Act 2: "What will happen?" (model predictions)             │
└─────────────────────────────────────────────────────────────┘