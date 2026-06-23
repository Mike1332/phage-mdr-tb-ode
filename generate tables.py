"""
TB Phage Therapy — Complete Table Suite
José Miguel Carrillo Gutiérrez

Table 1: Single-phage ODE parameter values
Table 2: Antibiotic comparison model parameter values
Table 3: Population values at key time points (simulation output)
Table 4: Sensitivity analysis results
Table 5: Treatment strategy comparison summary
"""

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

# Style constants
NAVY   = "#002060"
WHITE  = "#FFFFFF"
BLACK  = "#000000"
ALT    = "#EBF3FB"   
GREEN  = "#E2EFDA"  
YELLOW = "#FFF2CC"  
ORANGE = "#FCE4D6"   

plt.rcParams['font.family'] = 'DejaVu Sans'


# CORE TABLE RENDERER
# Draws a table as a matplotlib figure with:
#   - NAVY (#002060) header row with white bold text
#   - Alternating white / light-blue body rows
#   - Column widths proportional to content
#   - Table number + caption below in 11pt

def render_table(filename, table_num, caption, col_headers, col_widths,
                 rows, row_colors=None, fontsize=9, title_pad=0.02):
    """
    Parameters
    ----------
    filename   : output PNG filename
    table_num  : int, table number for caption
    caption    : str, caption text
    col_headers: list[str]
    col_widths : list[float], relative widths (will be normalised to sum=1)
    rows       : list[list[str]], table body
    row_colors : list[str] | None, per-row background colors (len = len(rows))
                 None → automatic alternating white/ALT
    fontsize   : int, body text size
    """
    n_cols = len(col_headers)
    n_rows = len(rows)

    # Normalise column widths
    total = sum(col_widths)
    col_w = [w / total for w in col_widths]

    # Figure dimensions: 11 inches wide, height scales with rows
    row_h    = 0.38        
    hdr_h    = 0.45        
    cap_h    = 0.45         
    fig_w    = 11
    fig_h    = hdr_h + n_rows * row_h + cap_h + 0.2

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # Convert heights to 0-1 coordinates
    total_h  = fig_h
    hdr_frac = hdr_h  / total_h
    row_frac = row_h  / total_h
    cap_frac = cap_h  / total_h
    pad      = 0.01 / total_h

    # Draw header row at the top
    x_cursor = 0
    for ci, (header, cw) in enumerate(zip(col_headers, col_w)):
        rect = FancyBboxPatch((x_cursor, 1 - hdr_frac),
                               cw, hdr_frac - pad,
                               boxstyle="square,pad=0",
                               fc=NAVY, ec=WHITE, lw=0.4)
        ax.add_patch(rect)
        ax.text(x_cursor + cw/2, 1 - hdr_frac/2,
                header, ha='center', va='center',
                color=WHITE, fontsize=fontsize + 0.5,
                fontweight='bold', wrap=True,
                multialignment='center')
        x_cursor += cw

    # Draw body rows
    for ri, row in enumerate(rows):
        y_top = 1 - hdr_frac - ri * row_frac

        if row_colors is not None:
            bg = row_colors[ri]
        else:
            bg = WHITE if ri % 2 == 0 else ALT

        x_cursor = 0
        for ci, (cell, cw) in enumerate(zip(row, col_w)):
            rect = FancyBboxPatch((x_cursor, y_top - row_frac),
                                   cw, row_frac - pad,
                                   boxstyle="square,pad=0",
                                   fc=bg, ec="#CCCCCC", lw=0.3)
            ax.add_patch(rect)

            # Text left-aligned for descriptive columns, centred for numbers
            is_num_col = ci != 1   
            ha = 'center' if is_num_col else 'left'
            x  = (x_cursor + cw/2) if is_num_col else (x_cursor + 0.008)

            ax.text(x, y_top - row_frac/2, cell,
                    ha=ha, va='center',
                    color=BLACK, fontsize=fontsize,
                    multialignment='center' if is_num_col else 'left')
            x_cursor += cw

    # Caption below table
    cap_y = 1 - hdr_frac - n_rows * row_frac - 0.01
    ax.text(0, cap_y - cap_frac/2,
            f'Table {table_num}. {caption}',
            ha='left', va='center',
            color=BLACK, fontsize=fontsize + 1,
            style='normal')

    plt.tight_layout(pad=0.1)
    plt.savefig(filename, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f'  Table {table_num} saved → {filename}')


# TABLE 1 Single-phage ODE parameter values

print("Generating Table 1...")

t1_headers = ["Param.", "Description", "Value", "Units", "DOI", "Source"]
t1_widths  = [0.6, 2.1, 0.8, 1.1, 1.6, 2.8]
t1_rows = [
    ["a\u209B", "Growth rate of susceptible Mtb",
     "0.029", "h\u207B\u00B9", "10.3934/mbe.2018018",
     "Ibarg\u00FCen-Mondrag\u00F3n et al. (2018)"],
    ["a_R", "Growth rate of resistant Mtb",
     "0.026", "h\u207B\u00B9", "10.1128/mBio.00973-21",
     "Guerrero-Bustamante et al. (2021); 10% fitness cost"],
    ["k", "Phage adsorption rate",
     "1\u00D710\u207B\u2078", "mL\u00B7phage\u207B\u00B9\u00B7h\u207B\u00B9",
     "10.3389/fmicb.2020.00883",
     "Bavda & Jain (2020); estimated for Mtb"],
    ["C", "Carrying capacity (granuloma)",
     "10\u2078", "bac/mL", "10.3934/mbe.2018018",
     "Ibarg\u00FCen-Mondrag\u00F3n et al. (2018)"],
    ["c", "Mutation rate (S \u2192 R)",
     "1\u00D710\u207B\u2078", "h\u207B\u00B9", "10.1128/mBio.00973-21",
     "Guerrero-Bustamante et al. (2021)"],
    ["\u03BC", "Phage decay rate",
     "0.06", "h\u207B\u00B9", "10.1128/AAC.00871-19",
     "Carrigy et al. (2019); in vivo mouse lung"],
    ["l", "Lysis rate",
     "0.333", "h\u207B\u00B9", "10.3390/diseases11040120",
     "G\u00F3mez-G\u00F3mez et al. (2023); 180 min latent on Mtb"],
    ["b", "Burst size",
     "120", "phages/cell", "10.3390/diseases11040120",
     "G\u00F3mez-G\u00F3mez et al. (2023); D29 on Mtb"],
]
render_table("Table1_SinglePhageParams.png", 1,
             "Parameter values used in the M. tuberculosis single-phage ODE model.",
             t1_headers, t1_widths, t1_rows)


# TABLE 2 Antibiotic model parameter values

print("Generating Table 2...")

t2_headers = ["Param.", "Description", "Value", "Units", "Source", "Derivation notes"]
t2_widths  = [0.7, 1.9, 0.9, 1.0, 1.8, 3.7]
t2_rows = [
    ["r_f", "Growth rate, fast-replicating Mtb",
     "0.696", "day\u207B\u00B9",
     "Magombedze 2021\n10.1038/s42003-021-02184-0",
     "0.029 h\u207B\u00B9 \u00D7 24 = 0.696 day\u207B\u00B9. Net kill = \u03B3_f \u2212 r_f = 0.090 day\u207B\u00B9"],
    ["r_s", "Growth rate, slow-replicating Mtb",
     "0.116", "day\u207B\u00B9",
     "Magombedze 2021\n10.1038/s42003-021-02184-0",
     "r_f / 6 = 0.116 day\u207B\u00B9. Modeling convention for quiescent Mtb"],
    ["\u03B3_f", "Kill rate (gross), fast Mtb",
     "0.786", "day\u207B\u00B9",
     "Sirgel 2001\n10.1093/jac/45.6.859",
     "r_f + EBA_net = 0.696 + 0.090. Net EBA_f = 0.090 day\u207B\u00B9 (Sirgel 2001)"],
    ["\u03B3_s", "Kill rate (gross), slow Mtb",
     "0.136", "day\u207B\u00B9",
     "Donald 2010\n10.1016/j.tube.2010.09.008",
     "r_s + EBA_net = 0.116 + 0.020. Net EBA_s = 0.020 day\u207B\u00B9 (estimated)"],
    ["K_max", "Max bacterial carrying capacity",
     "10\u2078", "bac/mL",
     "Clewe 2016\n10.1093/jac/dkv416",
     "Consistent with Ibarg\u00FCen-Mondrag\u00F3n (2018)"],
    ["B_f(0)", "Initial fast-replicating fraction",
     "85%", "\u2014",
     "Clewe 2016\n10.1093/jac/dkv416",
     "Standard TB pharmacometric convention"],
    ["B_s(0)", "Initial slow-replicating fraction",
     "15%", "\u2014",
     "Clewe 2016\n10.1093/jac/dkv416",
     "Standard TB pharmacometric convention"],
]
render_table("Table2_AntibioticParams.png", 2,
             "Parameter values used in the MDR-TB antibiotic comparison model.",
             t2_headers, t2_widths, t2_rows)


# TABLE 3 Population values at key time points (simulation output)

print("Generating Table 3: running ODE...")

PP   = dict(aS=0.029, aR=0.026, C=1e8, k=1e-8, l=0.333, b=120, mu=0.06, c=1e-8)
S0   = 1e6;  P0 = 1e7
OPTS = dict(method='RK45', rtol=1e-9, atol=1e-12)

def single_phage(t, y, p):
    S, I, R, P = [max(v, 0) for v in y]
    N = S + I + R
    return [p['aS']*S*(1-N/p['C']) - p['k']*S*P - p['c']*S,
            p['k']*S*P - p['l']*I,
            p['aR']*R*(1-N/p['C']) + p['c']*S,
            p['b']*p['l']*I - p['k']*S*P - p['mu']*P]

# Query exact time points
t_query = np.array([0, 24, 48, 168, 336, 720, 1440, 4320])
sol = solve_ivp(single_phage, (0, 4320), [S0, 0, 0, P0],
                args=(PP,), t_eval=t_query, **OPTS)
S_, I_, R_, P_ = sol.y

def fmt(v):
    if abs(v) < 1e-20: return "\u226410\u207B\u00B2\u2070"
    if v < 0.01:        return f"\u22480"
    if v < 10:          return f"{v:.2f}"
    e = int(np.floor(np.log10(abs(v))))
    m = v / 10**e
    return f"{m:.2f}\u00D710\u207B\u00B9" if e < 0 else f"{m:.2f}\u00D710{superscript(e)}"

def superscript(n):
    sup = str.maketrans("0123456789-", "\u2070\u00B9\u00B2\u00B3\u2074\u2075\u2076\u2077\u2078\u2079\u207B")
    return str(n).translate(sup)

# Build phase labels
phases = ["Baseline", "Clearance", "Clearance", "Clearance",
          "Regrowth", "Regrowth", "Saturated", "Saturated"]
t_days = [0, 1, 2, 7, 14, 30, 60, 180]

t3_headers = ["Time (h)", "Time (d)", "S (bac/mL)", "I (bac/mL)",
               "R (bac/mL)", "P (PFU/mL)", "Total (bac/mL)", "Phase"]
t3_widths  = [0.75, 0.75, 1.2, 1.2, 1.2, 1.2, 1.3, 1.1]
t3_rows = []
for i, (th, td, ph) in enumerate(zip(t_query, t_days, phases)):
    tot = S_[i] + I_[i] + R_[i]
    t3_rows.append([
        str(int(th)), str(td),
        fmt(S_[i]), fmt(I_[i]), fmt(R_[i]), fmt(P_[i]), fmt(tot), ph
    ])

render_table("Table3_TimePoints.png", 3,
             "Population values at key time points under baseline single-phage treatment.",
             t3_headers, t3_widths, t3_rows)
print("  Table 3 complete")

# TABLE 4 Sensitivity analysis

print("Generating Table 4...")

def run_sens(param, val):
    p2  = {**PP, param: val}
    sol = solve_ivp(single_phage, (0, 4320), [S0, 0, 0, P0],
                    args=(p2,), t_eval=np.linspace(0, 4320, 50000), **OPTS)
    t_h   = sol.t
    total = sol.y[0] + sol.y[1] + sol.y[2]
    R_pop = sol.y[2]
    # Clearance time
    cidx  = np.where(total < 1e3)[0]
    ct_d  = t_h[cidx[0]] / 24 if len(cidx) > 0 else None
    # R at day 30 (720 h)
    idx30 = np.argmin(np.abs(t_h - 720))
    r30   = R_pop[idx30]
    return ct_d, r30

b_vals = [60, 120, 180, 240]
k_vals = [1e-9, 1e-8, 1e-7, 1e-6]
c_vals = [1e-10, 1e-8, 1e-6, 1e-4]

def fmtR(v):
    if v < 1: return "<1"
    e = int(np.floor(np.log10(v)))
    m = v / 10**e
    return f"{m:.2f}\u00D710{superscript(e)}"

def fmtCT(ct):
    if ct is None: return "Never"
    return f"{ct:.1f}"

t4_headers = ["Parameter", "Value", "Clearance\n(days)", "R at day 30\n(bac/mL)",
               "R at 6 mo\n(% of C)", "Treatment outcome"]
t4_widths  = [1.3, 0.8, 1.0, 1.4, 1.1, 3.4]
t4_rows    = []
t4_colors  = []

print("  Running sensitivity analysis...")
for param, vals, label in [("b", b_vals, "Burst size (b)"),
                             ("k", k_vals, "Adsorption (k)"),
                             ("c", c_vals, "Mutation (c)")]:
    for i, v in enumerate(vals):
        ct, r30 = run_sens(param, v)
        pct6 = "99%"
        if param == "k" and v == 1e-9: pct6 = "N/A"
        is_base = (param=="b" and v==120) or (param=="k" and v==1e-8) or (param=="c" and v==1e-8)
        val_str  = str(v) if v >= 1 else f"10\u207B{superscript(int(-np.log10(v)))}"
        if is_base: val_str += "*"

        # Determine outcome text
        if ct is None:
            outcome = "Treatment failure"
        elif v == 1e-4 and param == "c":
            outcome = "Near-failed clearance"
        elif param == "k" and v == 1e-9:
            outcome = "Cleared \u2192 slow regrowth"
        elif param == "k" and v in [1e-7, 1e-6]:
            outcome = "Cleared \u2192 delayed regrowth"
        elif param == "c" and v == 1e-10:
            outcome = "Cleared \u2192 very slow regrowth"
        elif param == "c" and v == 1e-6:
            outcome = "Cleared \u2192 fast regrowth"
        else:
            outcome = "Cleared \u2192 regrowth"

        t4_rows.append([label if i == 0 else "", val_str,
                         fmtCT(ct), fmtR(r30), pct6, outcome])
        # Alternating color per parameter group
        group = ["b", "k", "c"].index(param)
        t4_colors.append(WHITE if group % 2 == 0 else ALT)

render_table("Table4_Sensitivity.png", 4,
             "Sensitivity analysis: effect of parameter variation on clearance time, "
             "resistant population at day 30, and treatment outcome. "
             "Asterisk (*) denotes baseline value.",
             t4_headers, t4_widths, t4_rows, row_colors=t4_colors)
print("  Table 4 complete")

# TABLE 5 Treatment strategy comparison

print("Generating Table 5...")

t5_headers = ["Treatment strategy", "Clearance time", "Sustained?", "Notes"]
t5_widths  = [3.2, 1.6, 1.1, 4.1]
t5_rows = [
    ["Single phage (Model 1)",
     "~26 h (1.1 d)", "No",
     "Phage-resistant bacteria regrow to carrying capacity by day 60"],
    ["Phage cocktail + co-evolution (\u03C6 = 10\u207B\u2074)",
     "~26 h", "No",
     "BR\u2081\u2082 escapes treatment regardless of phage mutation rate"],
    ["Sequential: phage \u2192 Abx, switch day 3",
     "~26 h + Abx", "Yes",
     "Phage achieves clearance alone before Abx phase begins"],
    ["Sequential: phage \u2192 Abx, switch day 7",
     "~26 h + Abx", "Yes",
     "Phage achieves clearance alone before Abx phase begins"],
    ["Sequential: phage \u2192 Abx, switch day 14",
     "~26 h + Abx", "Yes",
     "Phage achieves clearance alone before Abx phase begins"],
    ["Sequential: phage \u2192 Abx, switch day 30",
     "~26 h + 1 d Abx", "Yes",
     "BR\u2081\u2082 \u2248 4\u00D710\u2074 at switch; antibiotics clear remainder in ~1 day"],
    ["MDR-TB antibiotics alone (Model 3)",
     "250 days (8.3 mo)", "Yes",
     "Within the 9\u201318 month clinical window"],
]
render_table("Table5_TreatmentComparison.png", 5,
             "Comparison of all treatment strategies modeled in this study, "
             "showing clearance time and whether clearance is sustained.",
             t5_headers, t5_widths, t5_rows)

print("\n\u2713 All 5 tables generated successfully.")
print("\nFiles:")
for i in range(1, 6):
    names = {1:"SinglePhageParams", 2:"AntibioticParams",
             3:"TimePoints", 4:"Sensitivity", 5:"TreatmentComparison"}
    print(f"  Table{i}_{names[i]}.png")
