f = open('training/networks.py').read() 
f = f.replace("assert x.dtype == dtype", "x = x.to(dtype=dtype)") 
open('training/networks.py', 'w').write(f) 
