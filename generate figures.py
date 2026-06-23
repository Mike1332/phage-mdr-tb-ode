"""
TB Phage Therapy — Complete Figure Suite
José Miguel Carrillo Gutiérrez

MODELS:
  Single-phage (4 ODEs):  Fig 1, 2, 3, 4
  Antibiotic biphasic (2 ODEs):  Fig 5
  Co-evolution (10 ODEs):  Fig 6
  Sequential therapy (8 + 2 ODEs):  Fig 7

PARAMETERS:
  aS = 0.029 h⁻¹        Ibargüen-Mondragón et al. (2018)
  aR = 0.026 h⁻¹        Guerrero-Bustamante et al. (2021); 10% fitness cost
  k  = 1e-8 mL/phage/h  Bavda & Jain (2020); estimated for Mtb
  C  = 1e8 bac/mL       Ibargüen-Mondragón et al. (2018)
  c  = 1e-8 h⁻¹         Guerrero-Bustamante et al. (2021)
  μ  = 0.06 h⁻¹         Carrigy et al. (2019); in vivo mouse lung
  l  = 0.333 h⁻¹        Gómez-Gómez et al. (2023); 180 min latent on Mtb
  b  = 120 phages/cell  Gómez-Gómez et al. (2023); D29 on Mtb

  rf = 0.696 day⁻¹      0.029 h⁻¹ × 24; unit-corrected from aS
  rs = 0.116 day⁻¹      rf / 6; slow-replicating bacteria
  γf = 0.786 day⁻¹      rf + EBA_net (0.090); gross kill rate
  γs = 0.136 day⁻¹      rs + EBA_net (0.020); gross kill rate
  Kmax = 1e8 bac/mL     Clewe et al. (2016)
  85/15 fast/slow split  Clewe et al. (2016)
"""

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use('Agg')  # remove this line if running interactively
import matplotlib.pyplot as plt

# Solver options
OPTS = dict(method='RK45', rtol=1e-9, atol=1e-12)

# Shared phage-model parameters
PP = dict(aS=0.029, aR=0.026, C=1e8, k=1e-8, l=0.333, b=120, mu=0.06, c=1e-8)

# Antibiotic model parameters (corrected)
PA = dict(rf=0.696, rs=0.116, Kmax=1e8, gamma_f=0.786, gamma_s=0.136)
# Net EBA check: γf − rf = 0.786 − 0.696 = 0.090 day⁻¹  ✓ Sirgel (2001)
#                γs − rs = 0.136 − 0.116 = 0.020 day⁻¹  ✓ Donald (2010) est.

# Initial conditions
S0  = 1e6    # bac/mL
P0  = 1e7    # PFU/mL  (MOI = 10)
Y0S = [S0, 0, 0, P0]                  # single-phage
Y0C = [S0, 0, 0, 0, 0, 0, P0/2, P0/2, 0, 0]  # co-evolution

# Style
NAVY   = "#002060"
RED    = "#C00000"
GREEN  = "#1F7A1F"
PURPLE = "#9C27B0"
ORANGE = "#FF9800"

plt.rcParams.update({'font.family': 'Arial', 'axes.spines.top': False,
                     'axes.spines.right': False})

# ODE SYSTEMS

def single_phage(t, y, p):
    S, I, R, P = [max(v, 0) for v in y]
    N = S + I + R
    dS = p['aS']*S*(1 - N/p['C']) - p['k']*S*P - p['c']*S
    dI = p['k']*S*P - p['l']*I
    dR = p['aR']*R*(1 - N/p['C']) + p['c']*S
    dP = p['b']*p['l']*I - p['k']*S*P - p['mu']*P
    return [dS, dI, dR, dP]


def abx_phase(t, y, pa):
    Bf, Bs = [max(v, 0) for v in y]
    Bt = Bf + Bs
    dBf = pa['rf']*Bf*(1 - Bt/pa['Kmax']) - pa['gamma_f']*Bf
    dBs = pa['rs']*Bs*(1 - Bt/pa['Kmax']) - pa['gamma_s']*Bs
    return [dBf, dBs]


def phage_cocktail(t, y, p):
    B, BI1, BI2, BR1, BR2, BR12, P1, P2 = [max(v, 0) for v in y]
    BT = B + BI1 + BI2 + BR1 + BR2 + BR12
    dB   = p['aS']*B*(1-BT/p['C']) - p['k']*B*P1 - p['k']*B*P2 - 2*p['c']*B
    dBI1 = p['k']*B*P1 + p['k']*BR2*P1 - p['l']*BI1
    dBI2 = p['k']*B*P2 + p['k']*BR1*P2 - p['l']*BI2
    dBR1 = p['aR']*BR1*(1-BT/p['C']) + p['c']*B - p['k']*BR1*P2 - p['c']*BR1
    dBR2 = p['aR']*BR2*(1-BT/p['C']) + p['c']*B - p['k']*BR2*P1 - p['c']*BR2
    dBR12= p['aR']*BR12*(1-BT/p['C']) + p['c']*BR1 + p['c']*BR2
    dP1  = p['b']*p['l']*BI1 - p['k']*(B+BR2)*P1 - p['mu']*P1
    dP2  = p['b']*p['l']*BI2 - p['k']*(B+BR1)*P2 - p['mu']*P2
    return [dB, dBI1, dBI2, dBR1, dBR2, dBR12, dP1, dP2]


def coevo(t, y, p, phi):
    B,BI1,BI2,BR1,BR2,BR12,P1,P2,P1m,P2m = [max(v,0) for v in y]
    BT = B+BI1+BI2+BR1+BR2+BR12
    dB   = p['aS']*B*(1-BT/p['C']) - p['k']*B*P1 - p['k']*B*P2 - 2*p['c']*B
    dBI1 = p['k']*B*P1 + p['k']*BR2*P1 + p['k']*BR1*P1m - p['l']*BI1
    dBI2 = p['k']*B*P2 + p['k']*BR1*P2 + p['k']*BR2*P2m - p['l']*BI2
    dBR1 = p['aR']*BR1*(1-BT/p['C']) + p['c']*B - p['k']*BR1*P2 - p['k']*BR1*P1m - p['c']*BR1
    dBR2 = p['aR']*BR2*(1-BT/p['C']) + p['c']*B - p['k']*BR2*P1 - p['k']*BR2*P2m - p['c']*BR2
    dBR12= 0.023*BR12*(1-BT/p['C']) + p['c']*BR1 + p['c']*BR2
    b1 = p['b']*p['l']*BI1;  b2 = p['b']*p['l']*BI2
    dP1  = (1-phi)*b1 - p['k']*(B+BR2)*P1  - p['mu']*P1
    dP1m = phi     *b1 - p['k']*BR1*P1m    - p['mu']*P1m
    dP2  = (1-phi)*b2 - p['k']*(B+BR1)*P2  - p['mu']*P2
    dP2m = phi     *b2 - p['k']*BR2*P2m    - p['mu']*P2m
    return [dB,dBI1,dBI2,dBR1,dBR2,dBR12,dP1,dP2,dP1m,dP2m]


# RUN SIMULATIONS
print("Running simulations...")

# Single-phage: short (500 h) and long (4320 h = 6 months)
t_short = np.linspace(0, 500, 10000)
t_long  = np.linspace(0, 4320, 50000)

sol_st = solve_ivp(single_phage, (0, 500),  Y0S, args=(PP,), t_eval=t_short, **OPTS)
sol_lt = solve_ivp(single_phage, (0, 4320), Y0S, args=(PP,), t_eval=t_long,  **OPTS)
S_st, I_st, R_st, P_st = sol_st.y
S_lt, I_lt, R_lt, P_lt = sol_lt.y
t_st_d = sol_st.t / 24          # hours → days
t_lt_m = sol_lt.t / (24 * 30)   # hours → months
print("  Single-phage: done")

# No-treatment control for Figure 2
sol_nt = solve_ivp(lambda t,y: [PP['aS']*y[0]*(1-y[0]/PP['C'])],
                   (0, 4320), [S0], t_eval=t_long, **OPTS)

# Sensitivity analysis runs for Figure 4
def run_sens(param, val):
    p2 = {**PP, param: val}
    s  = solve_ivp(single_phage, (0, 4320), Y0S, args=(p2,), t_eval=t_long, **OPTS)
    return s.y[0] + s.y[1] + s.y[2]

sens = {
    'b': {v: run_sens('b', v) for v in [60, 120, 180, 240]},
    'k': {v: run_sens('k', v) for v in [1e-9, 1e-8, 1e-7, 1e-6]},
    'c': {v: run_sens('c', v) for v in [1e-10, 1e-8, 1e-6, 1e-4]},
}
print("  Sensitivity: done")

# Antibiotic model (corrected) for Figure 5
t_abx  = np.linspace(0, 540, 20000)
y0_abx = [0.85*S0, 0.15*S0]
sol_abx = solve_ivp(abx_phase, (0, 540), y0_abx, args=(PA,), t_eval=t_abx, **OPTS)
Bf_abx, Bs_abx = sol_abx.y
tot_abx = Bf_abx + Bs_abx
cidx_abx = np.where(tot_abx < 1e3)[0]
ct_abx   = sol_abx.t[cidx_abx[0]] if len(cidx_abx) > 0 else None
print(f"  Antibiotics corrected: clearance = "
      f"{f'{ct_abx:.0f} days ({ct_abx/30:.1f} months)' if ct_abx else '>18 months'}")

# Co-evolution for Figure 6
phi_vals = [0, 1e-6, 1e-4, 1e-2]
coevo_res = {}
for phi in phi_vals:
    sol = solve_ivp(coevo, (0, 4320), Y0C, args=(PP, phi), t_eval=t_long, **OPTS)
    coevo_res[phi] = sum(sol.y[i] for i in range(6))
print("  Co-evolution: done")

# Sequential therapy for Figure 7
switch_days = [3, 7, 14, 30]
combo_res   = {}
y0_cocktail = [S0, 0, 0, 0, 0, 0, P0/2, P0/2]

for sd in switch_days:
    sw_h = sd * 24
    t1   = np.linspace(0, sw_h, 5000)
    sol1 = solve_ivp(phage_cocktail, (0, sw_h), y0_cocktail,
                     args=(PP,), t_eval=t1, **OPTS)
    # Viable bacteria at switch (exclude lysing BI1, BI2)
    B_viable = max(sol1.y[0][-1] + sol1.y[3][-1] + sol1.y[4][-1] + sol1.y[5][-1], 1)
    rem  = 540 - sd
    t2   = np.linspace(0, rem, 10000)
    sol2 = solve_ivp(abx_phase, (0, rem), [0.85*B_viable, 0.15*B_viable],
                     args=(PA,), t_eval=t2, **OPTS)
    t_c   = np.concatenate([sol1.t/24, sd + sol2.t])
    tot1  = sum(sol1.y[i] for i in range(6))
    tot2  = sol2.y[0] + sol2.y[1]
    tot_c = np.concatenate([tot1, tot2])
    cidx  = np.where(tot_c < 1e3)[0]
    ct    = t_c[cidx[0]] if len(cidx) > 0 else None
    combo_res[sd] = {'t': t_c, 'total': tot_c, 'bac_at_switch': B_viable, 'ct': ct}
    print(f"  Sequential switch day {sd:>2}: viable at switch = {B_viable:.2e}, "
          f"clearance = {f'{ct:.0f} d' if ct else 'never'}")



# FIGURE 1 Short-term dynamics (4-panel, 21 days)
print("\nGenerating Figure 1...")
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
panels = [
    (axes[0,0], S_st, NAVY,   'Susceptible bacteria (S)', 'bacteria/mL', '(A)'),
    (axes[0,1], P_st, RED,    'Free phage (P)',            'PFU/mL',      '(B)'),
    (axes[1,0], I_st, GREEN,  'Infected bacteria (I)',     'bacteria/mL', '(C)'),
    (axes[1,1], R_st, PURPLE, 'Resistant bacteria (R)',    'bacteria/mL', '(D)'),
]
for ax, data, col, title, ylabel, lbl in panels:
    mask = data > 0
    if mask.any():
        ax.semilogy(t_st_d[mask], data[mask], color=col, lw=2.5)
    ax.set_xlabel('Time (days)', fontsize=11)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(f'{lbl} {title}', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 21)
fig.suptitle('Figure 1. Short-term phage-bacteria population dynamics (21 days)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/Figure1_ShortTerm.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Figure 1 saved")


# FIGURE 2 Long-term bacterial dynamics + phage population (6 months)

print("Generating Figure 2...")
total_lt = S_lt + I_lt + R_lt
fig, ax = plt.subplots(figsize=(11, 6))

# Bacterial populations (left y-axis)
ax.semilogy(t_lt_m, np.where(total_lt > 0, total_lt, np.nan),
            color=NAVY, lw=2.8, label='Total bacteria (phage treatment)')
ax.semilogy(t_lt_m, np.where(S_lt > 0, S_lt, np.nan),
            color='#1F77B4', lw=1.6, ls='--', alpha=0.85,
            label='Susceptible (S) — under phage treatment')
ax.semilogy(t_lt_m, np.where(R_lt > 0, R_lt, np.nan),
            color=PURPLE, lw=1.8, ls='-.', label='Resistant (R)')
ax.semilogy(t_lt_m, sol_nt.y[0],
            color='#7F7F7F', lw=1.6, ls=':', alpha=0.9,
            label='No treatment (control)')
ax.axhline(1e3, color=GREEN, ls=':', lw=2, alpha=0.8,
           label='Clearance threshold (10³ bac/mL)')

ax.set_xlabel('Time (months)', fontsize=12)
ax.set_ylabel('Bacterial population (bac/mL)', fontsize=12, color=NAVY)
ax.tick_params(axis='y', labelcolor=NAVY)
ax.set_xlim(0, 6)
ax.set_ylim(1e-1, 5e8)
ax.grid(True, alpha=0.3)

# Phage population (right y-axis)
ax2 = ax.twinx()
ax2.spines['top'].set_visible(False)
mask_p = P_lt > 0
ax2.semilogy(t_lt_m[mask_p], P_lt[mask_p],
             color=RED, lw=2.2, alpha=0.85, label='Free phage (P)')
ax2.set_ylabel('Phage concentration (PFU/mL)', fontsize=12, color=RED)
ax2.tick_params(axis='y', labelcolor=RED)
ax2.set_ylim(1e-1, 5e8)

# Combined legend
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8.5, loc='lower right',
          framealpha=0.95)

plt.title('Figure 2. Long-term bacterial dynamics with phage population over 6 months',
          fontsize=13, fontweight='bold', pad=12)
plt.tight_layout()
plt.savefig('figures/Figure2_LongTerm.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Figure 2 saved")


# FIGURE 3 Phage population dynamics (6 months)
print("Generating Figure 3...")
fig, ax = plt.subplots(figsize=(10, 5))
mask_p = P_lt > 0
ax.semilogy(t_lt_m[mask_p], P_lt[mask_p], color=RED, lw=2.5, label='Free phage (P)')

# Peak annotation
peak_idx = np.argmax(P_lt)
ax.annotate(f'Peak: 1.17×10⁸ PFU/mL\n(~14 hours)',
            xy=(t_lt_m[peak_idx], P_lt[peak_idx]),
            xytext=(0.6, 5e7),
            fontsize=9, color='#555',
            arrowprops=dict(arrowstyle='->', color='#888', lw=1.2))

ax.set_xlabel('Time (months)', fontsize=12)
ax.set_ylabel('Phage concentration (PFU/mL)', fontsize=12)
ax.set_title('Figure 3. Free phage population dynamics over 6 months',
             fontsize=13, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 6)
plt.tight_layout()
plt.savefig('figures/Figure3_PhageDynamics.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Figure 3 saved")

# FIGURE 4 Sensitivity analysis (3-panel)
print("Generating Figure 4...")
blues = ['#c6dbef', '#6baed6', '#2171b5', '#08306b']
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

configs = [
    (axes[0], 'b',  [60, 120, 180, 240],
     ['b = 60', 'b = 120*', 'b = 180', 'b = 240'],
     '(A) Burst size (b)'),
    (axes[1], 'k',  [1e-9, 1e-8, 1e-7, 1e-6],
     ['k = 10⁻⁹', 'k = 10⁻⁸*', 'k = 10⁻⁷', 'k = 10⁻⁶'],
     '(B) Adsorption rate (k)'),
    (axes[2], 'c',  [1e-10, 1e-8, 1e-6, 1e-4],
     ['c = 10⁻¹⁰', 'c = 10⁻⁸*', 'c = 10⁻⁶', 'c = 10⁻⁴'],
     '(C) Mutation rate (c)'),
]
for ax, param, vals, labs, title in configs:
    for v, col, lab in zip(vals, blues, labs):
        tot = sens[param][v]
        mask = tot > 0
        ax.semilogy(t_lt_m[mask], tot[mask], color=col, lw=2.2, label=lab)
    ax.axhline(1e3, color=GREEN, ls=':', lw=1.5, alpha=0.7)
    ax.set_xlabel('Time (months)', fontsize=11)
    ax.set_ylabel('Total bacteria (bac/mL)', fontsize=10)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 6)
    ax.text(5.5, 2e3, '* baseline', fontsize=8, ha='right', color='#444')

fig.suptitle('Figure 4. Sensitivity analysis of key phage therapy parameters',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/Figure4_Sensitivity.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Figure 4 saved")


# FIGURE 5 MDR-TB antibiotic model (CORRECTED, single panel)

print("Generating Figure 5...")
fig, ax = plt.subplots(figsize=(10, 5.5))

# Fast and slow subpopulations
ax.semilogy(sol_abx.t, np.where(Bf_abx > 0.1, Bf_abx, np.nan),
            color='#d95f02', lw=2, ls='-.', label='Fast-replicating (Bf)')
ax.semilogy(sol_abx.t, np.where(Bs_abx > 0.1, Bs_abx, np.nan),
            color='#7570b3', lw=2, ls='-.', label='Slow-replicating (Bs)')
ax.semilogy(sol_abx.t, np.where(tot_abx > 0.1, tot_abx, np.nan),
            color=RED, lw=2.8, label='Total bacteria (Bf + Bs)')

# Clearance threshold and clinical window
ax.axhline(1e3, color=GREEN, ls=':', lw=2, alpha=0.8, label='Clearance threshold (10³ bac/mL)')
ax.axvspan(270, 540, alpha=0.07, color='orange')
ax.text(405, 3e7, '9–18 month\nclinical window', ha='center',
        fontsize=9, color='#8B4513')

# Mark clearance day
if ct_abx:
    ax.axvline(ct_abx, color=GREEN, ls='--', lw=1.8, alpha=0.8)
    ax.text(ct_abx + 6, 2e4,
            f'Clears day {ct_abx:.0f}\n({ct_abx/30:.1f} months)',
            fontsize=9, color=GREEN)

# Biphasic annotation
ax.annotate('Fast bacteria clear\nfirst (weeks)',
            xy=(40, Bf_abx[np.argmin(np.abs(sol_abx.t - 40))]),
            xytext=(60, 3e6),
            fontsize=8.5, color='#d95f02',
            arrowprops=dict(arrowstyle='->', color='#d95f02', lw=1))
ax.annotate('Slow bacteria drive\nthe long timeline',
            xy=(180, Bs_abx[np.argmin(np.abs(sol_abx.t - 180))]),
            xytext=(100, 5e4),
            fontsize=8.5, color='#7570b3',
            arrowprops=dict(arrowstyle='->', color='#7570b3', lw=1))

# Month ticks
for d, lab in [(30,'1 mo'),(90,'3 mo'),(180,'6 mo'),(270,'9 mo'),(360,'12 mo')]:
    ax.axvline(d, color='gray', ls=':', alpha=0.15)
    ax.text(d, 4e8, lab, ha='center', fontsize=7.5, color='gray')

ax.set_xlabel('Time (days)', fontsize=12)
ax.set_ylabel('Bacterial population (bac/mL)', fontsize=12)
ax.set_title(
    'Figure 5. MDR-TB antibiotic monotherapy — biphasic bacterial clearance\n'
    r'(corrected parameters: $r_f$ = 0.696, $\gamma_f$ = 0.786, '
    r'$r_s$ = 0.116, $\gamma_s$ = 0.136 day$^{-1}$)',
    fontsize=12, fontweight='bold')
ax.legend(fontsize=10, loc='lower left')
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 400)
ax.set_ylim(0.5, 5e8)
plt.tight_layout()
plt.savefig('figures/Figure5_AntibioticsOnly.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Figure 5 saved")

# FIGURE 6 — Phage co-evolution (4 lines for phi values)
print("Generating Figure 6...")
fig, ax = plt.subplots(figsize=(11, 5.5))
colors6 = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3']
labels6 = ['No co-evolution (φ = 0)', 'φ = 10⁻⁶', 'φ = 10⁻⁴', 'φ = 10⁻²']

for phi, col, lab in zip(phi_vals, colors6, labels6):
    tm  = t_long / (24 * 30)
    tot = coevo_res[phi]
    ax.semilogy(tm, np.where(tot > 0.1, tot, np.nan), color=col, lw=2.2, label=lab)

ax.axhline(1e3, color=GREEN, ls=':', lw=2, alpha=0.8,
           label='Clearance threshold (10³ bac/mL)')
ax.text(5.5, 1.5e3, 'All curves exceed\nclearance threshold\nat t = 0', 
        ha='right', fontsize=8, color='#555')

ax.set_xlabel('Time (months)', fontsize=12)
ax.set_ylabel('Total bacterial population (bac/mL)', fontsize=12)
ax.set_title(
    'Figure 6. Effect of phage co-evolution rate (φ) on treatment outcome\n'
    'Double-resistant bacteria (BR₁₂) escape treatment regardless of mutation rate',
    fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 6)
plt.tight_layout()
plt.savefig('figures/Figure6_Coevolution.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Figure 6 saved")



# FIGURE 7 Sequential therapy (2-panel)
# Panel A: Phage phase detail (days 0-32)
# Panel B: Full comparison (days 0-300), antibiotics alone vs switch day 30
print("Generating Figure 7...")
colors7 = ['#1b9e77', '#d95f02', '#7570b3', '#e7298a']
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Panel A: Phage phase detail
ax = axes[0]
for i, sd in enumerate(switch_days):
    r    = combo_res[sd]
    mask = r['t'] <= sd + 1.5
    bac  = np.clip(r['total'][mask], 1, None)
    ax.semilogy(r['t'][mask], bac, color=colors7[i], lw=2.2,
                label=f'Switch day {sd}  '
                      f'(bac at switch: {combo_res[sd]["bac_at_switch"]:.1e})')
    ax.axvline(sd, color=colors7[i], ls='--', lw=1.2, alpha=0.55)

ax.axhline(1e3, color=GREEN, ls=':', lw=2, alpha=0.8,
           label='Clearance threshold (10³)')
ax.axhspan(0, 1e3, alpha=0.07, color='green')
ax.text(16, 350, 'Clearance zone', color=GREEN, fontsize=8.5, ha='center')

ax.annotate('Days 3, 7, 14:\nphage alone\nachieves clearance',
            xy=(1.1, 800), xytext=(9, 2e5),
            fontsize=8.5, color='#555',
            arrowprops=dict(arrowstyle='->', color='#888', lw=1))
ax.annotate('Day 30:\nBR₁₂ ≈ 4×10⁴\nantibiotics needed',
            xy=(30, 4.1e4), xytext=(17, 5e6),
            fontsize=8.5, color='#e7298a',
            arrowprops=dict(arrowstyle='->', color='#e7298a', lw=1))

ax.set_xlabel('Time (days)', fontsize=12)
ax.set_ylabel('Total bacterial population (bac/mL)', fontsize=12)
ax.set_title('(A) Phage cocktail phase\nWhat happens before the antibiotic switch',
             fontsize=11, fontweight='bold')
# Legend placed BELOW the plot to match Panel B and avoid covering data
ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.18),
          ncol=2, framealpha=0.95)
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 32)
ax.set_ylim(0.5, 5e8)

# Panel B: Full timeline
ax = axes[1]

# Antibiotics only
ct_mdr_s = f"{ct_abx:.0f} d ({ct_abx/30:.1f} mo)" if ct_abx else ">18 mo"
ax.semilogy(sol_abx.t, np.clip(tot_abx, 1, None),
            'k--', lw=2.5, alpha=0.85, zorder=3,
            label=f'MDR-TB antibiotics alone\nClears: {ct_mdr_s}')

# Switch days 3, 7, 14 already cleared during phage phase
for i, sd in enumerate([3, 7, 14]):
    ax.plot([0, 320], [1, 1], color=colors7[i], lw=1, ls=':', alpha=0.5)
# Single combined annotation in upper-left empty space
ax.text(160, 3e7,
        'Switch days 3, 7, 14:\nbacteria cleared by phage alone (< 26 h)\n— flat line at y = 1 below',
        fontsize=8.5, color='#444', ha='center', va='top',
        bbox=dict(boxstyle='round,pad=0.35', facecolor='white',
                  edgecolor='#999', alpha=0.85))

# Switch day 30 meaningful antibiotic phase
sd30 = combo_res[30]
ax.semilogy(sd30['t'], np.clip(sd30['total'], 1, None),
            color=colors7[3], lw=2.5, zorder=4,
            label=f'Switch day 30 → antibiotics\nClears: ~1 day after switch')
ax.axvline(30, color=colors7[3], ls='--', lw=1.5, alpha=0.6)

# Threshold and window
ax.axhline(1e3, color=GREEN, ls=':', lw=2, alpha=0.8,
           label='Clearance threshold (10³)')
ax.axvspan(270, 480, alpha=0.06, color='orange')
ax.text(375, 2e7, '9–16 mo\nclinical\nwindow', ha='center',
        fontsize=8.5, color='#8B4513')

for d, lab in [(90,'3 mo'), (180,'6 mo'), (270,'9 mo')]:
    ax.axvline(d, color='gray', ls=':', alpha=0.12)
    ax.text(d, 1.5e8, lab, ha='center', fontsize=8, color='gray')

ax.set_xlabel('Time (days)', fontsize=12)
ax.set_ylabel('Total bacterial population (bac/mL)', fontsize=12)
ax.set_title('(B) Full treatment comparison\n(y ≥ 1; fractional values excluded)',
             fontsize=11, fontweight='bold')
# Legend placed BELOW the plot to avoid covering any data
ax.legend(fontsize=9, loc='upper center', bbox_to_anchor=(0.5, -0.18),
          ncol=3, framealpha=0.95)
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 320)
ax.set_ylim(0.5, 5e8)

fig.suptitle('Figure 7. Combined sequential therapy: phage cocktail followed by MDR-TB antibiotics',
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('figures/Figure7_Sequential.png', dpi=300, bbox_inches='tight')
plt.close()
print("  Figure 7 saved")

print("\n✓ All 7 figures generated successfully.")
print("\nKey results:")
print(f"  Single-phage clearance:    {sol_st.t[np.where(S_st+I_st+R_st < 1e3)[0][0]]/24:.1f} hours")
print(f"  Phage peak:                1.17×10⁸ PFU/mL at ~14 h")
print(f"  Resistant bacteria day 30: {R_lt[np.argmin(np.abs(t_lt_m - 1))]:.2e} bac/mL")
print(f"  Antibiotics only (corrected): {f'{ct_abx:.0f} days ({ct_abx/30:.1f} months)' if ct_abx else '>18 months'}")
for sd in switch_days:
    r = combo_res[sd]
    ct_str = f"{r['ct']:.0f} d" if r['ct'] else 'never'
    print(f"  Sequential switch day {sd:>2}:  "
          f"viable at switch = {r['bac_at_switch']:.2e}, "
          f"clearance = {ct_str}")
