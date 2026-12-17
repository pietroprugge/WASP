from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import taurex           

from taurex.cache import OpacityCache, CIACache
from taurex.planet import Planet
from taurex.stellar import BlackbodyStar
from taurex.temperature import Isothermal
from taurex.chemistry import TaurexChemistry, ConstantGas
from taurex.model import TransmissionModel
from taurex.contributions import AbsorptionContribution, CIAContribution, RayleighContribution
from taurex.binning import FluxBinner

ROOT = Path('/home/nunzio_viola/computational/group9_')
XSECS = ROOT / 'data' / 'xsecs'
CIA = ROOT / 'data' / 'cia' / 'hitran'

class Forward_Model:

    def __init__(self, config: dict):

        params = config["forward_model"]
        self.output_file = ROOT / params["output_file"]

        self.planet_mass = params['planet_mass_Mj']
        self.planet_radius = params['planet_radius_Rj']
        self.star_radius = params['star_radius_Rsun']
        self.star_temperature = params['star_t_K']
        self.atm_temperature = params['atm_t_K']
        self.n_layers = params['n_layers']
        self.p_min_Pa = params['p_min_Pa']
        self.p_max_Pa = params['p_max_Pa']
        self.he_h2_ratio = params['he_h2_ratio']
        self.seed = params['seed']


    #def load_spectrum(self):
     #  if not self.spectrum_path.is_file():
      #     raise FileNotFoundError(f"File not found: {self.spectrum_path}")
        
        #self.obs = ObservedSpectrum(str(self.spectrum_path))
        #print("Observed spectrum:", self.spectrum_path)
        #print("Number of points:", len(self.obs.spectrum))
        #print("Wavelength range:",self.obs.wavelengthGrid.min(),self.obs.wavelengthGrid.max(), "µm")
        #print("Median uncertainty:",np.median(self.obs.errorBar) * 1e6, "ppm")


    def setup_opacities(self):
        OpacityCache().clear_cache()
        OpacityCache().set_opacity_path(str(XSECS))
        CIACache().set_cia_path(str(CIA))

        required = {'H2O', 'CH4', 'CO2', 'CO'}
        available = set(OpacityCache().find_list_of_molecules()) #set converte elenco in un insieme, permette di fare operazioni di confronto tra insiemi
        missing = required - available
        assert not missing, f'Opacità molecolari mancanti: {sorted(missing)}' #un insieme vuoto è considerato falso, quindi se missing non è vuoto, l'assert fallisce e stampa le molecole mancanti
        print('TauREx:', taurex.__version__)
        print('Opacità richieste disponibili:', ', '.join(sorted(required)))


    def setup_chemistry(self):
        molecules = ['H2O', 'CH4', 'CO2', 'CO']
        rng = np.random.default_rng(self.seed)
        abundances = 10.0 ** rng.uniform(-8, -2, size=len(molecules)) #rng.uniform genera numeri casuali uniformemente distribuiti tra -8 e -2, size specifica quanti numeri generare, in questo caso 4, uno per ogni molecola
        self.chemistry = TaurexChemistry(fill_gases=['H2', 'He'], ratio=self.he_h2_ratio)
        for mol, value in zip(molecules, abundances):   #zip accoppia gli elementi di due liste, in questo caso molecole e abbondanze, e restituisce un iteratore di tuple (molecola, abbondanza)
            self.chemistry.addGas(ConstantGas(mol, mix_ratio=float(value)))

        for mol, value in zip(molecules, abundances):
            print(f'{mol:4s}: {value:.10e}')

    def setup_atmosphere(self):
        self.planet = Planet(planet_mass=self.planet_mass,planet_radius=self.planet_radius        )
        self.star = BlackbodyStar(temperature=self.star_temperature,radius=self.star_radius        )
        self.atm_temperature = Isothermal(T=self.atm_temperature)

        
    def setup_transmission_model(self):    
        self.tm = TransmissionModel(
            planet=self.planet,
            star=self.star,
            temperature_profile=self.atm_temperature,
            chemistry=self.chemistry,
            nlayers=self.n_layers,
            atm_min_pressure=self.p_min_Pa,
            atm_max_pressure=self.p_max_Pa,
        )
        self.tm.add_contribution(AbsorptionContribution())
        self.tm.add_contribution(CIAContribution(cia_pairs=['H2-H2', 'H2-He']))
        self.tm.add_contribution(RayleighContribution())
        self.tm.build()
        print("Computing initial atmospheric model...", flush=True)
        print("Atmospheric model successfully initialized.")
 

    def build_model(self):

        self.native_result = self.tm.model()
        native_wn = np.asarray(self.native_result[0])  #asarray converte la lista in un array numpy
        
        
    #def save_binned_spectrum(self): 

        N_BINS = 1000
        TARGET_WN = np.sort(1e4 / np.logspace(-0.4, 1.1, N_BINS)) #logspace genera numeri equispaziati in logaritmo tra 10^-0.4 e 10^1.1, 1e4/ converte da micron a wavenumber, sort ordina in ordine crescente
        self.binner = FluxBinner(wngrid=TARGET_WN)  #flux binner è un oggetto che permette di binare i dati in base a un grid di wavenumber 
        bin_wn, bin_depth, _, _ = self.binner.bin_model(self.native_result) 

        wavelength_um = 1e4 / np.asarray(bin_wn, dtype=float)
        depth = np.asarray(bin_depth, dtype=float)
        order = np.argsort(wavelength_um)  #argsort restituisce gli indici che ordinerebbero le lunghezze d'onda in ordine crescente.
        wavelength_um = wavelength_um[order]
        depth = depth[order]
        uncertainty = np.full(depth.shape, 1e-5, dtype=float) #full crea un array di dimensione come depth riempito con il valore 1e-5 

        print('Punti nativi:', len(native_wn))
        print('Punti finali:', len(wavelength_um))
        print(f'Intervallo: {wavelength_um[0]:.6f}–{wavelength_um[-1]:.6f} µm')
        print(f'Transit depth: {depth.min():.6f}–{depth.max():.6f}')


       
        name = 'WASP-39b'
        spectrum_path = ROOT / 'assignment3' / 'taskE3' / f'{name}_assignment3_taskE_spectrum.dat'

        # 3 colonne: micrometri, transit depth frazionaria, errore frazionario (10 ppm)
        np.savetxt(
            spectrum_path,
            np.column_stack([wavelength_um, depth, uncertainty]),
            fmt='%.10e',
            header='wavelength_um transit_depth_fraction uncertainty_fraction',
        )


    def run(self):
        print("\n=== Atmospheric Retrieval ===")
        #self.load_spectrum()
        self.setup_opacities()
        self.setup_chemistry()
        self.setup_atmosphere()
        self.setup_transmission_model()
        self.build_model()
        #self.save_binned_spectrum()
        print("\n=== Atmospheric Forward Model completed ===")