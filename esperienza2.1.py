import numpy as np
import emcee
import matplotlib.pyplot as plt
import corner

file_dati = "phot1.dat"
t_obs, m_obs, err_m = np.loadtxt(file_dati, usecols=(0, 1, 2), unpack=True)

t_obs = t_obs - 2450000.0  #togliere offsetttt !!!

t_min = np.min(t_obs) 
t_max = np.max(t_obs)

def calcola_magnitudine(t, theta):
    u0, t0, tE, mT, f = theta
    
    u = np.sqrt(u0**2 + ((t - t0) / tE)**2)
    
    A = (u**2 + 2.0) / (u * np.sqrt(u**2 + 4.0)) #magnificazione senza blending
    
    return mT - 2.5 * np.log10(f * A + (1.0 - f))

def log_prior(theta):
    u0, t0, tE, mT, f = theta
    
    if (0 < u0 < 10) and (t_min < t0 < t_max) and (0 < tE < 1000) and (5 < mT < 20) and (0 < f <= 1):
        return 0.0
    return -np.inf

def log_likelihood(theta, t_obs, m_obs, err_m):
    m_model = calcola_magnitudine(t_obs, theta)
    
    # Calcolo della log-likelihood gaussiana
    B = ((m_obs - m_model) / err_m)**2
    norm = np.log(2.0 * np.pi * err_m**2)
    return -0.5 * np.sum(B + norm)

def log_probability(theta, t_obs, m_obs, err_m):
    lp = log_prior(theta)
    
    if not np.isfinite(lp):
        return -np.inf
    
    return lp + log_likelihood(theta, t_obs, m_obs, err_m)


#  guardo i dati
u0_guess = 0.15      # Un allineamento stretto per giustificare quel picco enorme
t0_guess = 10075.0   # Guardando le tacche, il picco sembra esattamente a 3/4 tra 10000 e 10100
tE_guess = 50.0      # Ci sta, la campana è visibilmente larga
mT_guess = 18.6      # La baseline che hai messo è perfetta
f_guess  = 0.5       # Ottimo punto di partenza                 

stima_iniziale = np.array([u0_guess, t0_guess, tE_guess, mT_guess, f_guess])

n_dim = len(stima_iniziale)
n_walkers = 32

# Inizializza i camminatori sparpagliandoli nell'intorno dello 0.1% della stima

pos_iniziali = stima_iniziale + 1e-3 * np.abs(stima_iniziale) * np.random.randn(n_walkers, n_dim)

# Inizializza il sampler
sampler = emcee.EnsembleSampler(n_walkers, n_dim, log_probability, args=(t_obs, m_obs, err_m))
#se il camminatore propone un valore fuori dai limiti, log_prior restituirà -inf => camminatore respinto

n_steps = 10000
print(f"Lancio MCMC con {n_steps} step per {n_walkers} camminatori...")
sampler.run_mcmc(pos_iniziali, n_steps, progress=True)
print("Campionamento completato.")

# tolgo primi step per esser sicuro di uscire dalla fase di ambientamento
burn_in = 2000
campioni = sampler.get_chain(discard=burn_in, flat=True)

labels = ["u_0", "t_0-10075", "t_E", "m_T", "f"]

print("\nGenerazione del corner plot in corso...")

# Genera il Corner Plot (mappe 2D + istogrammi 1D sulla diagonale)
fig_corner = corner.corner(
    campioni, 
    labels=labels, 
    quantiles=[0.025, 0.5, 0.975], # Mostra le linee verticali per mediana e 1 sigma
    show_titles=True,            # Stampa i valori numerici sopra gli istogrammi
    title_kwargs={"fontsize": 12}
)

# --- INIZIO MODIFICA: Formattazione personalizzata per t_E ---
# t_E è il terzo parametro (indice 2)
idx_tE = 2
tE_campioni = campioni[:, idx_tE]

# Calcola i quantili coerentemente con quelli passati a corner()
q_low, q_med, q_high = np.quantile(tE_campioni, [0.025, 0.5, 0.975])

# Calcola le incertezze superiore e inferiore
err_plus = q_high - q_med
err_minus = q_med - q_low

# Formatta la stringa in stile matematico usando 1 sola cifra decimale (.1f)
titolo_tE = f"${labels[idx_tE]} = {q_med:.1f}^{{+{err_plus:.1f}}}_{{-{err_minus:.1f}}}$"

# corner.corner crea internamente una griglia di assi (n_dim x n_dim). 
# Gli istogrammi 1D si trovano sulla diagonale principale.
axes = np.array(fig_corner.axes).reshape((n_dim, n_dim))
axes[idx_tE, idx_tE].set_title(titolo_tE, fontsize=12)

print("\ncompletato corner plot")
# Salva l'immagine e la mostra
fig_corner.savefig('corner_plot_correlazioni1.png', dpi=300, bbox_inches='tight')
plt.show()