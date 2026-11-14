import re, json
CLAIMS=[ # (key, claim as used in the paper, regex evidence that must appear in the source text)
 ("ho2020ddpm","DDPMs; training predicts the added noise eps (simplified objective)", r"predict\s*\S*\s*from|ε-prediction|predicting\s+\S*\s*noise|simplified objective|L\s*simple"),
 ("hoogeboom2021argmax","multinomial diffusion for categorical data", r"[Mm]ultinomial [Dd]iffusion"),
 ("kotelnikov2023tabddpm","TabDDPM: Gaussian diffusion for numerical, multinomial diffusion for categorical features", r"multinomial diffusion"),
 ("kotelnikov2023tabddpm","TabDDPM uses an MLP denoiser", r"MLP"),
 ("kotelnikov2023tabddpm","TabDDPM preprocesses numerical features with a quantile transformer", r"[Qq]uantile[Tt]ransformer|quantile transform"),
 ("kotelnikov2023tabddpm","TabDDPM outperforms GAN/VAE alternatives", r"TabDDPM\s+(significantly\s+)?outperforms"),
 ("nichol2021improved","cosine noise schedule", r"cosine (noise )?schedule"),
 ("abadi2016dpsgd","DP-SGD: per-example gradient clipping and Gaussian noise", r"clip"),
 ("abadi2016dpsgd","DP-SGD adds Gaussian noise", r"Gaussian noise"),
 ("dwork2014algorithmic","post-processing: DP is preserved under arbitrary post-processing", r"[Pp]ost-[Pp]rocessing"),
 ("mironov2017renyi","Renyi differential privacy (composition accounting)", r"R\s*[ée´]+\s*nyi\s+[Dd]ifferential\s+[Pp]rivacy"),
 ("yousefpour2021opacus","Opacus: DP training library for PyTorch, per-sample gradients", r"per-sample gradient"),
 ("xu2019ctgan","CTGAN proposed", r"CTGAN"),
 ("xu2019ctgan","TVAE proposed in same paper", r"TVAE"),
 ("xie2018dpgan","DPGAN adds noise to gradients during training", r"noise to (the )?gradients"),
 ("qian2023synthcity","synthcity: open-source library for benchmarking synthetic data generators", r"open-source"),
 ("qian2023synthcity","synthcity includes DP-GAN / DPGAN", r"DP-?GAN"),
 ("xiao2024cpack","C-Pack releases BGE embedding models incl. English", r"BGE"),
 ("xiao2024cpack","English models released", r"English"),
 ("strack2014impact","Diabetes 130-US source: 130 US hospitals, 1999-2008", r"130 (US )?hospitals|1999[–-]2008"),
 ("chen2016xgboost","XGBoost scalable tree boosting", r"tree boosting"),
 ("shokri2017mia","membership inference: decide whether a record was in the training set", r"membership inference"),
 ("chen2020ganleaks","distance-based MIA against generative models: closest generated sample", r"closest|nearest"),
 ("hilprecht2019monte","Monte Carlo MIA against generative models using generated samples near a record", r"Monte Carlo"),
 ("zhao2021ctabgan","DCR used as privacy metric", r"[Dd]istance to [Cc]losest [Rr]ecord|DCR"),
 ("park2018tablegan","DCR used as privacy metric (table-GAN)", r"[Dd]istance to (the )?[Cc]losest [Rr]ecord|DCR"),
 ("esteban2017rcgan","Train on Synthetic, Test on Real (TSTR)", r"Train on Synthetic,? Test on Real|TSTR"),
 ("choi2017medgan","medGAN: synthetic EHR with high-dimensional discrete variables (binary/count)", r"high-dimensional discrete"),
 ("borisov2023great","GReaT: LLM generates tabular data via textual encoding", r"textual|text"),
 ("dockhorn2023dpdm","DP diffusion models trained with DP-SGD", r"DP-SGD"),
 ("mueller2025cdtd","CDTD pushes categorical diffusion into continuous embedding space", r"pushes the diffusion process for categorical data into embedding space"),
 ("mueller2025cdtd","CDTD decodes categorical embeddings with a softmax classifier trained by cross-entropy", r"classifier that predicts the .{1,10} class probabilities and is trained to minimize the cross-entropy"),
 ("truda2023tablediffusion","TableDiffusion: differentially private diffusion model for tabular data trained with DP-SGD", r"TableDiffusion.{1,150}differentially-?private stochastic gradient descent \(DP-SGD\)"),
 ("zhu2025dptldm","DP-TLDM: autoencoder trained with DP-SGD plus latent diffusion model for tabular synthesis", r"autoencoder network to encode the tabular data and a latent diffusion model.{1,150}DP-SGD to train the auto-?encoder"),
 ("pedregosa2011sklearn","scikit-learn", r"Scikit-learn"),
 ("loshchilov2019adamw","AdamW decoupled weight decay", r"decoupl"),
 ("kingma2015adam","Adam optimiser", r"Adam"),
]
rep=[]
for k,claim,rx in CLAIMS:
    t=re.sub(r"\s+"," ",open(f"fulltext/{k}.txt",errors="ignore").read())
    m=list(re.finditer(rx,t))
    snip=t[max(0,m[0].start()-150):m[0].end()+150] if m else ""
    rep.append(dict(key=k,claim=claim,pattern=rx,hits=len(m),evidence=snip))
    print(("FOUND " if m else "MISSING"),f"{k:<24} hits={len(m):<4} {claim}")
    if m: print("        …",snip[:300].replace("\n"," "),"…")
json.dump(rep,open("claim_evidence.json","w"),indent=1)
