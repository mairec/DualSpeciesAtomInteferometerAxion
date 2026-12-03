from Interferometer import Interferometer 
from Test import test_spid, test_coupling_function, test_ggn_psd, dilaton_test, test_resonant_mode, test_atmospheric_ggn_psd

Inf = "Test/Data/Test_Aion_10.yaml"
iso = "ConfigurationFiles/Isotopes.yaml"
AI = Interferometer(Inf, iso)



Inf2 = "Test/Data/Test_AION_100_Intermediate.yaml"
AI2 = Interferometer(Inf2, iso)

test_ggn_psd(AI2)

test_coupling_function(AI2)

factor = 1 
test_spid(AI)
dilaton_test(AI, "m", factor) 
dilaton_test(AI, "me", factor)
dilaton_test(AI, "e", factor)
dilaton_test(AI, "deltam", factor)

test_resonant_mode(AI)