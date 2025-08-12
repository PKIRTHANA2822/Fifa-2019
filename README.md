# Project: FIFA Player Analysis — Predicting Player Overall Rating
![images](https://github.com/user-attachments/assets/488fd578-5729-4e03-af83-a881615beda1)
# Title
- FIFA Player Analysis — Predicting Player Overall (and Top-tier Classification)
# Objective
- Build a reproducible machine-learning workflow using the Footballer.csv FIFA dataset to:
- Predict a player's Overall rating (regression) from their attributes, or
- Classify whether a player is Top-tier (e.g. top 25% by Overall) — (classification).
### Deliverables: cleaned dataset, EDA report, feature engineering notebook, trained model(s) with evaluation, saved model and a predictions CSV.
# Why we use this project
- Real-world, high-dimensional sports dataset — great for practicing data cleaning, feature engineering, and model building.
- Mix of numeric, categorical, and messy text fields (prices, URLs) that require practical preprocessing.
- Useful for recommender / scouting systems, automated valuation, and educational demonstrations of modeling pipelines.
# Data overview (quick)
- ~89 columns (attributes like Overall, Potential, technical attributes, Club, Nationality, Value, Wage, Release Clause).
- Typical problems to expect: missing values, columns to drop (URLs, photos), string encoded monetary values ("€226.5M"), categorical levels (positions/clubs), and outliers.
# Step-by-step approach
- Load & inspect: pd.read_csv, data.info(), data.describe(), data.isnull().sum().
- Clean & basic preprocessing: drop irrelevant columns (Photo, Flag, Unnamed: 0 if duplicate index), convert monetary strings to numeric, convert dtypes.
- Exploratory Data Analysis (EDA): distributions, correlations, position-wise statistics, age vs overall, club-level aggregates, missingness visualization.
- Feature engineering: create aggregated skill scores, position encodings, age bins, indicators like is_goalkeeper, numeric conversions for values/wages.
- Feature selection: remove multicollinear or low-importance features using correlation threshold, tree-based importance, RFE or Lasso.
- Modeling (Regression / Classification): build pipelines, cross-validate, tune hyperparameters (Grid/Random Search), evaluate.
- Testing & final evaluation: final metrics on hold-out test set, residual analysis, and error breakdown by position/age.
- Outputs & deployment: save model, prediction CSV, visual report, and brief README with instructions.
- Exploratory Data Analysis (what to do + example commands)
# Basic checks:
data.shape
data.info()
data.head()
data.isnull().sum().sort_values(ascending=False).head(30)
# Monetary conversion helper (Value / Wage / Release Clause):
import re
from numpy import nan
def money_to_float(x):
    if pd.isna(x):
        return nan
    s = str(x).strip().replace('€','')
    if s == '':
        return nan
    factor = 1
    if s.endswith('M'):
        factor = 1e6
        s = s[:-1]
    elif s.endswith('K'):
        factor = 1e3
        s = s[:-1]
    try:
        return float(s) * factor
    except:
        # remove commas, fallback
        s2 = re.sub('[^0-9\.]','', s)
        return float(s2) * factor

# apply: data['Value_num'] = data['Value'].apply(money_to_float)
### Visuals to create:
- Histograms of Overall, Potential, Age, Value_num, Wage_num.
- Boxplots of Overall by Position (or by Club).
- Heatmap of correlations among numeric skill attributes (to find highly correlated features).
- Scatter: Potential vs Overall, Age vs Overall.
- Bar: top clubs by average Overall.
# Missingness & outliers: use missingno (matrix, heatmap) and boxplot to view outliers (Value & Wage often heavily skewed).
- Feature selection (approach & examples)
- Goals: reduce dimensionality, remove redundant features, keep predictive signals.
# Techniques:
- Drop non-informative columns (URLs, images, IDs that don't convey value unless used as keys).
- Low variance filter for columns with nearly-single value.
- Correlation filter: if two features have correlation > 0.95, drop one.
- Tree-based importance (RandomForest/XGBoost) and SelectFromModel.
- Lasso (L1) for sparse linear models and RFE (Recursive Feature Elimination).
### Example: feature importance with RandomForest
- from sklearn.ensemble import RandomForestRegressor
- from sklearn.model_selection import train_test_split
- X = features_df
- y = data['Overall']
- X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=42)
- rf = RandomForestRegressor(n_estimators=200, random_state=42)
- rf.fit(X_train, y_train)
- importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
- print(importances.head(30))
# Feature engineering (ideas & code)
- Currency to numeric: Value_num, Wage_num, ReleaseClause_num.
- Position processing: derive primary_position from Position or Best Positions string; group positions into categories (GK, DEF, MID, ATT).
- Age buckets: age_group = pd.cut(Age, bins=[15,20,23,26,30,40], labels=["Teen","Young","Peak","LatePeak","Veteran"]).
### Aggregate skill indices (averages or weighted sums):
- attack_score = mean of attributes like Finishing, Positioning, ShotPower, LongShots, Composure
- defence_score = mean of Marking, StandingTackle, SlidingTackle, Aggression
- technical_score = mean of Dribbling, BallControl, Passing
- Goalkeeper flag: is_gk = position == 'GK' and use separate GK-only features for GK models.
- Club / Country aggregates: club_mean_overall, club_mean_age, number_of_high_overalls_in_club.
- Potential gap: potential_gap = Potential - Overall (useful to identify rising talents).
- Example: create attack_score
- attack_cols = ['Finishing','ShotPower','LongShots','BallControl','Dribbling']
- features_df['attack_score'] = features_df[attack_cols].mean(axis=1)
- Model training (pipelines & models)
- Pipeline design (sketch)
- Numerical pipeline: SimpleImputer(strategy='median') -> StandardScaler()
- Categorical pipeline: SimpleImputer(strategy='most_frequent') -> OneHotEncoder(handle_unknown='ignore')
- ColumnTransformer to combine.
- Model choices
- Regression (predict Overall): LinearRegression / Ridge / Lasso, RandomForestRegressor, XGBRegressor, GradientBoostingRegressor.
- Classification (top-tier): LogisticRegression (with class weights), RandomForestClassifier, XGBoostClassifier, SVM, LightGBM.
- Example (scikit-learn) - RandomForest regression inside pipeline
- from sklearn.pipeline import Pipeline
- from sklearn.compose import ColumnTransformer
- from sklearn.preprocessing import StandardScaler, OneHotEncoder
- from sklearn.impute import SimpleImputer
- from sklearn.ensemble import RandomForestRegressor
- from sklearn.model_selection import GridSearchCV
- num_cols = [c for c in X.columns if X[c].dtype in ['int64','float64']]
- cat_cols = [c for c in X.columns if X[c].dtype == 'object']
- num_pipe = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
- cat_pipe = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(handle_unknown='ignore'))])
- preproc = ColumnTransformer([('num', num_pipe, num_cols), ('cat', cat_pipe, cat_cols)])
- pipeline = Pipeline([('preproc', preproc), ('model', RandomForestRegressor(random_state=42))])
- param_grid = {
    'model__n_estimators': [100, 300],
    'model__max_depth': [10, 20, None]
}
- gs = GridSearchCV(pipeline, param_grid, cv=5, scoring='neg_root_mean_squared_error', n_jobs=-1)
- gs.fit(X_train, y_train)
- print(gs.best_params_, gs.best_score_)
# Model testing & evaluation
- Split plan: train / validation / test (e.g., 70/15/15) or nested CV for robust tuning.
- Regression metrics: RMSE, MAE, R². Report test set RMSE and MAE and compare across models.
- Classification metrics (if doing Top-tier prediction): accuracy, precision, recall, F1, ROC AUC, confusion matrix.
- Error analysis: group model residuals by position, age group, and club to find systematic errors.
- Calibration & fairness: check if model systematically under/over-estimates for certain nationalities or positions.
# Code snippet for metrics (regression):
- from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
- preds = gs.predict(X_test)
- rmse = mean_squared_error(y_test, preds, squared=False)
- mae = mean_absolute_error(y_test, preds)
- r2 = r2_score(y_test, preds)
- print(f"RMSE: {rmse:.3f}, MAE: {mae:.3f}, R2: {r2:.3f}")
# Output (what to produce)
<img width="368" height="295" alt="Screenshot 2025-08-12 100207" src="https://github.com/user-attachments/assets/d347e273-10df-4516-a1d8-ab2cc702db93" />
