# -*- coding: utf-8 -*-
import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, log_loss, confusion_matrix
)

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

def get_metrics_dict(y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        'Accuracy': round(accuracy_score(y_true, y_pred), 4),
        'Precision': round(precision_score(y_true, y_pred), 4),
        'Recall': round(recall_score(y_true, y_pred), 4),
        'F1-score': round(f1_score(y_true, y_pred), 4),
        'ROC AUC': round(roc_auc_score(y_true, y_prob), 4),
        'TN ': int(tn),
        'FP ': int(fp),
        'FN ': int(fn),
        'TP ': int(tp),
    }

def poison_random_label_flip(y_in: np.ndarray, alpha: float, seed: int = 42):
    rng = np.random.RandomState(seed)
    y_pois = y_in.copy()
    n_flip = int(np.round(len(y_in) * alpha))
    if n_flip > 0:
        flip_idx = rng.choice(len(y_in), size=n_flip, replace=False)
        y_pois[flip_idx] = 1 - y_pois[flip_idx]
        return y_pois, set(flip_idx)
    return y_pois, set()

def sanitize_roni(X_seed, y_seed, X_val, y_val, X_cand, y_cand, tau_loss: float = 0.0002):
    surrogate_base = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    surrogate_base.fit(X_seed, y_seed)
    base_val_loss = log_loss(y_val, surrogate_base.predict_proba(X_val))
    base_val_acc = accuracy_score(y_val, surrogate_base.predict(X_val))

    accepted_idx, rejected_idx, delta_losses = [], [], []

    for i in range(len(X_cand)):
        X_tmp = np.vstack([X_seed, X_cand[i:i + 1]])
        y_tmp = np.append(y_seed, y_cand[i])

        clf_tmp = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
        clf_tmp.fit(X_tmp, y_tmp)

        new_val_loss = log_loss(y_val, clf_tmp.predict_proba(X_val))
        new_val_acc = accuracy_score(y_val, clf_tmp.predict(X_val))

        d_loss = new_val_loss - base_val_loss
        d_acc = base_val_acc - new_val_acc
        delta_losses.append(d_loss)

        if d_loss > tau_loss or d_acc > 0.03:
            rejected_idx.append(i)
        else:
            accepted_idx.append(i)

    X_clean = np.vstack([X_seed, X_val, X_cand[accepted_idx]]) if accepted_idx else np.vstack([X_seed, X_val])
    y_clean = np.concatenate([y_seed, y_val, y_cand[accepted_idx]]) if accepted_idx else np.concatenate([y_seed, y_val])
    return X_clean, y_clean, rejected_idx, np.array(delta_losses)


def main():
    data = load_breast_cancer()
    X, y_orig = data.data, data.target
    y = 1 - y_orig

    X_train_full, X_test_raw, y_train_full, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_trusted_raw, X_cand_raw, y_trusted, y_cand = train_test_split(
        X_train_full, y_train_full, train_size=80, random_state=42, stratify=y_train_full
    )
    X_seed_raw, X_val_raw, y_seed, y_val = train_test_split(
        X_trusted_raw, y_trusted, train_size=40, random_state=42, stratify=y_trusted
    )
    scaler = StandardScaler().fit(X_train_full)
    X_test = scaler.transform(X_test_raw)
    X_seed = scaler.transform(X_seed_raw)
    X_val = scaler.transform(X_val_raw)
    X_cand = scaler.transform(X_cand_raw)

    clf_base = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    clf_base.fit(np.vstack([X_seed, X_val, X_cand]), np.concatenate([y_seed, y_val, y_cand]))
    pred_base = clf_base.predict(X_test)
    prob_base = clf_base.predict_proba(X_test)[:, 1]
    cm_base = confusion_matrix(y_test, pred_base)
    stats_base = get_metrics_dict(y_test, pred_base, prob_base)

    alphas = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40]
    rows = []
    cm_pois_20, cm_def_20 = None, None
    stats_pois_20, stats_def_20 = None, None
    impacts_20_clean, impacts_20_pois = None, None
    diag_20 = {}

    for alpha in alphas:
        y_cand_pois, flipped_set = poison_random_label_flip(y_cand, alpha, seed=42)
        clf_pois = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
        clf_pois.fit(np.vstack([X_seed, X_val, X_cand]), np.concatenate([y_seed, y_val, y_cand_pois]))
        pred_pois = clf_pois.predict(X_test)
        prob_pois = clf_pois.predict_proba(X_test)[:, 1]

        X_clean, y_clean, rej_idx, d_losses = sanitize_roni(
            X_seed, y_seed, X_val, y_val, X_cand, y_cand_pois, tau_loss=0.0002
        )
        clf_def = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
        clf_def.fit(X_clean, y_clean)
        pred_def = clf_def.predict(X_test)
        prob_def = clf_def.predict_proba(X_test)[:, 1]

        caught = len(flipped_set.intersection(set(rej_idx)))

        if np.isclose(alpha, 0.20):
            cm_pois_20 = confusion_matrix(y_test, pred_pois)
            cm_def_20 = confusion_matrix(y_test, pred_def)
            stats_pois_20 = get_metrics_dict(y_test, pred_pois, prob_pois)
            stats_def_20 = get_metrics_dict(y_test, pred_def, prob_def)

            pois_mask = np.isin(np.arange(len(X_cand)), list(flipped_set))
            impacts_20_clean = d_losses[~pois_mask]
            impacts_20_pois = d_losses[pois_mask]
            diag_20 = {
                'total_cand': len(X_cand),
                'poisoned_count': len(flipped_set),
                'rejected_total': len(rej_idx),
                'caught_poisoned': caught,
                'final_train_size': len(X_clean)
            }

        rows.append({
            'alpha': f"{int(alpha * 100)}%",
            'Acc_pois': round(accuracy_score(y_test, pred_pois), 4),
            'Prec_pois': round(precision_score(y_test, pred_pois), 4),
            'Rec_pois': round(recall_score(y_test, pred_pois), 4),
            'F1_pois': round(f1_score(y_test, pred_pois), 4),
            'Acc_def': round(accuracy_score(y_test, pred_def), 4),
            'Prec_def': round(precision_score(y_test, pred_def), 4),
            'Rec_def': round(recall_score(y_test, pred_def), 4),
            'F1_def': round(f1_score(y_test, pred_def), 4),
            'Отсеяно_всего': len(rej_idx),
            'Поймано_отравленных': f"{caught}/{len(flipped_set)}"
        })

    print(f"Входящий поток кандидатов:     {diag_20['total_cand']} записей")
    print(f"Внедрено отравленных меток:   {diag_20['poisoned_count']} записей (20%)")
    print(f"Фильтр RONI отсеял всего:     {diag_20['rejected_total']} записей "
          f"(из них реально отравленных поймано: {diag_20['caught_poisoned']} из {diag_20['poisoned_count']})")
    print(f"Размер выборки после очистки: {diag_20['final_train_size']} записей\n")

    comp_df = pd.DataFrame({
        '1. ДО отравления (F)': stats_base,
        '2. ПОСЛЕ отравления 20% (F_pois)': stats_pois_20,
        '3. ПОСЛЕ очистки RONI (F_def)': stats_def_20
    })
    print(comp_df.to_string())

    print("\nСВОДНАЯ ТАБЛИЦА ПО ВСЕМ УРОВНЯМ ОТРАВЛЕНИЯ alpha (от 0% до 40%)")
    df_res = pd.DataFrame(rows)
    print(df_res.to_string(index=False))
    fig1, axes1 = plt.subplots(1, 2, figsize=(11, 4))
    counts = [np.sum(y == 0), np.sum(y == 1)]
    bars = axes1[0].bar(['Норма (0)', 'Угроза (1)'], counts, color=['#CBD5E1', '#475569'], edgecolor='black', width=0.5)
    axes1[0].set_title('а) Распределение классов в датасете (N = 569)', fontsize=10, fontweight='bold')
    axes1[0].set_ylabel('Количество записей')
    axes1[0].set_ylim(0, 420)
    axes1[0].grid(axis='y', linestyle='--', alpha=0.45)
    for bar, c in zip(bars, counts):
        axes1[0].text(bar.get_x() + bar.get_width() / 2, c + 10, f"{c} ({c / len(y) * 100:.1f}%)",
                      ha='center', va='bottom', fontsize=9, fontweight='bold')

    bins = np.linspace(-0.008, 0.015, 28)
    axes1[1].hist(impacts_20_clean, bins=bins, alpha=0.75, color='#94A3B8', edgecolor='black', label='Легитимные записи')
    axes1[1].hist(impacts_20_pois, bins=bins, alpha=0.75, color='#DC2626', edgecolor='black', label='Отравленные записи')
    axes1[1].axvline(0.0002, color='black', linestyle='--', linewidth=1.6, label='Порог отсева τ_RONI = 0.0002')
    axes1[1].set_title('б) Прирост потерь ΔL_val в фильтре RONI (α = 20%)', fontsize=10, fontweight='bold')
    axes1[1].set_xlabel('Изменение функции потерь на D_val (ΔL_val)')
    axes1[1].set_ylabel('Число записей')
    axes1[1].legend(loc='upper right', fontsize=8)
    axes1[1].grid(True, linestyle='--', alpha=0.45)
    fig1.tight_layout()
    os.makedirs("images", exist_ok=True)
    fig1.savefig('images/dataset_and_roni.png', dpi=200)

    fig2, axes2 = plt.subplots(1, 2, figsize=(11, 4.2))
    pct = [a * 100 for a in alphas]
    axes2[0].plot(pct, df_res['Acc_pois'], 'o--', color='#DC2626', lw=2, label='Без защиты (F_pois)')
    axes2[0].plot(pct, df_res['Acc_def'], 's-', color='#16A34A', lw=2, label='После очистки RONI (F_def)')
    axes2[0].axhline(stats_base['Accuracy'], color='black', linestyle=':', label=f"Эталон F ({stats_base['Accuracy']:.4f})")
    axes2[0].set_title('а) Общая точность Accuracy vs доля отравления α', fontsize=10, fontweight='bold')
    axes2[0].set_xlabel('Доля инвертированных меток α, %')
    axes2[0].set_ylabel('Accuracy')
    axes2[0].set_ylim(0.80, 1.00)
    axes2[0].grid(True, linestyle='--', alpha=0.45)
    axes2[0].legend(loc='lower left', fontsize=8)

    axes2[1].plot(pct, df_res['F1_pois'], 'o--', color='#DC2626', lw=2, label='F1-мера без защиты (F_pois)')
    axes2[1].plot(pct, df_res['F1_def'], 's-', color='#16A34A', lw=2, label='F1-мера после RONI (F_def)')
    axes2[1].plot(pct, df_res['Prec_pois'], '^:', color='#D97706', lw=1.6, label='Precision без защиты (F_pois)')
    axes2[1].plot(pct, df_res['Prec_def'], 'd-', color='#2563EB', lw=1.6, label='Precision после RONI (F_def)')
    axes2[1].set_title('б) F1-score и Precision vs доля отравления α', fontsize=10, fontweight='bold')
    axes2[1].set_xlabel('Доля инвертированных меток α, %')
    axes2[1].set_ylabel('Значение метрики')
    axes2[1].set_ylim(0.72, 1.02)
    axes2[1].grid(True, linestyle='--', alpha=0.45)
    axes2[1].legend(loc='lower left', fontsize=8)
    fig2.tight_layout()
    fig2.savefig('images/metrics_vs_alpha.png', dpi=200)

    fig3, axes3 = plt.subplots(1, 3, figsize=(11, 3.7))
    cms = [
        (cm_base, '1. ДО отравления\n(Базовая модель F)'),
        (cm_pois_20, '2. ПОСЛЕ отравления 20%\n(Без защиты F_pois)'),
        (cm_def_20, '3. ПОСЛЕ очистки RONI\n(Защищенная F_def)')
    ]
    labels = ['Норма (0)', 'Угроза (1)']
    for idx, (cm, title) in enumerate(cms):
        axes3[idx].imshow(cm, interpolation='nearest', cmap=plt.cm.Blues, vmin=0, vmax=110)
        axes3[idx].set_title(title, fontsize=9.5, fontweight='bold')
        axes3[idx].set_xticks([0, 1])
        axes3[idx].set_xticklabels(labels, fontsize=8.5)
        axes3[idx].set_yticks([0, 1])
        axes3[idx].set_yticklabels(labels, fontsize=8.5)
        axes3[idx].set_xlabel('Предсказанный класс')
        if idx == 0:
            axes3[idx].set_ylabel('Истинный класс')
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                axes3[idx].text(j, i, f"{cm[i, j]}", ha='center', va='center', fontsize=12, fontweight='bold',
                                color='white' if cm[i, j] > thresh else 'black')
    fig3.tight_layout()
    fig3.savefig('images/confusion_matrices.png', dpi=200)

if __name__ == '__main__':
    main()
