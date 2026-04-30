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
u0_guess = 0.2
t0_guess = 10070.0
tE_guess = 50.0
mT_guess = 18.6
f_guess  = 0.5                  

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
# (Tutto il tuo codice fino a sampler.run_mcmc...)

# 1. Estrazione della catena SENZA flat=True (manteniamo separati i camminatori)
catena_separata = sampler.get_chain(discard=2000)

labels = ["u_0", "t_0", "t_E", "m_T", "f"]
numero_camminatori_da_vedere = 10

print("\nGenerazione degli istogrammi sovrapposti per camminatore...")

# 2. Creo la figura con 5 grafici in riga (uno per parametro)
fig, axes = plt.subplots(1, 5, figsize=(15, 3))

for i in range(5):
    ax = axes[i]
    
    # 3. Disegno un istogramma separato per ciascuno dei 10 camminatori
    for camminatore in range(numero_camminatori_da_vedere):
        
        # Prendo tutti gli step (dopo il burn-in) di questo singolo camminatore
        dati_singolo_camminatore = catena_separata[:, camminatore, i]
        
        # Disegno l'istogramma solo come contorno (step) per non coprire gli altri
        ax.hist(dati_singolo_camminatore, bins=30, histtype='step', 
                alpha=0.3, color='k', density=True, linewidth=1.5)
    
    ax.set_title(labels[i])
    ax.set_yticks([]) # Nascondo i numeri sull'asse Y perché ci interessa solo la forma

plt.tight_layout()
plt.savefig('istogrammi_camminatori_sovrapposti.png', dpi=300)
plt.show()