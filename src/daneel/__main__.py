import argparse
from datetime import datetime, timezone
from daneel.atmosphere import Forward_Model
from daneel.parameters import Parameters
from pathlib import Path

import os 
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
stderr_fd = os.dup(2)
devnull = os.open(os.devnull, os.O_WRONLY)
#os.dup2(devnull, 2)

def main():
    parser = argparse.ArgumentParser(description="Model and analyse exoplanet transits.")

    parser.add_argument(
        "-i",
        "--input",
        dest="input_file",
        nargs = "+",
        type=str,
        required=True,
        help="Input par files to pass",
    )

    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("-t", "--transit", action="store_true", help="Plot a transit light curve")
    actions.add_argument("-b", "--best", nargs = "+", type = str, choices = ["rf","cnn","tree"] , help="Finding best hyperparamters for our model")
    actions.add_argument("-d", "--detection", nargs = "+", type = str, choices = ["rf","cnn","tree","show"] , help="Run exoplanet detection")
    actions.add_argument("--dream", action="store_true", help="Generate synthetic transit light curves using a GAN")
    actions.add_argument("-a", "--atmosphere", type=str, choices=["model", "retrieve", "show"], help="Run atmospheric forward model or retrieval")
    parser.add_argument("-o", "--output",nargs = "+", default="lc.png", help="Output image for --transit")

    args = parser.parse_args()

    """Launch Daneel"""
    start = datetime.now(timezone.utc)

    #loading our parameters and the name of the file
    input_pars = []
    name_files = []
    s = len(args.input_file) #length of our initial parameters
    for i in range(s):
        # Load parameters using your specified syntax for each file
        input_pars.append(Parameters(args.input_file[i]).params)
        name_files.append(Path(args.input_file[i]).name)

    if args.transit:
        from daneel.detection import Transit

        #if the user gives us n input we have two options:
        #n input = n output ---> we produce n images corresponding to all the inputs the user gave us 
        #n input, 1 output --> we create an image with all the light curve in the same plot 
        #n input != n output ---> ERROR!! otherwise we would have a loss of information for the light curves
        if((len(args.output)!= len(args.input_file)) and len(args.output) !=1):
            print("The number of input files is different compared to the number of output files")
        elif(len(args.output)==1):
           #before we compute all the fluxes and then we plot them together 
           flux = []
           transit1 = Transit(input_pars[0]['transit'])
           flux.append(transit1.compute_light_curve())
           for j in range (1,s):
                transit = Transit(input_pars[j]['transit'])
                flux.append(transit.compute_light_curve())
           transit1.plot_one_figure(flux,name_files,args.output[0])
        else:
            for j in range (s):
                transit = Transit(input_pars[j]['transit'])
                transit.plot_light_curve(name_files,args.output[j])


    elif args.detection:
        show = False
        if "show" in args.detection:
            show = True
            if(len(args.detection) == 1): parser.error("You need to specify the model in order to show something")
            args.detection.remove("show")
        if(len(args.detection) != s and len(args.detection)!=1 and s !=1):
            parser.error("The number of input files is different compared to the number of output files")
        else:
            for i in range(max(len(args.detection),s)):
                if(len(args.detection)==1): l = 0
                else: l = i
                if(s == 1): c = 0
                else: c = i
                if args.detection[l] == "rf":
                    from daneel.detection import RandomForestClassifier
                    rf = RandomForestClassifier(input_pars[c])
                    rf.run(show,name_files[c])
                elif (args.detection[l] == "tree"):
                    from daneel.detection import TreemodelClassifier
                    tree = TreemodelClassifier(input_pars[c])
                    tree.run(show,name_files[c])
                elif(args.detection[l] == "cnn"):
                    from daneel.detection import CnnClassifier
                    cnn = CnnClassifier(input_pars[c])
                    cnn.run(show,name_files[c])
                else:
                    parser.error("Method not implemented yet, pls come back layer or use cnn/tree/rf")

    elif args.best:
            if(len(args.best) != s and len(args.best)!=1 and s !=1):
                parser.error("The number of input files is different compared to the number of output files")
            else:
                for i in range(max(len(args.best),s)):
                    if(len(args.best)==1): l = 0
                    else: l = i
                    if(s == 1): c = 0
                    else: c = i
                    if args.best[l] == "rf":
                        from daneel.detection import RandomForestClassifier
                        rf = RandomForestClassifier(input_pars[c])
                        rf.evaluate_best_hyperparameters()
                    elif (args.best[l] == "tree"):
                        from daneel.detection import TreemodelClassifier
                        tree = TreemodelClassifier(input_pars[c])
                        tree.evaluate_best_hyperparameters()
                    elif (args.best[l] == "cnn"):
                        from daneel.detection import CnnClassifier
                        nne = CnnClassifier(input_pars[c])
                        nne.evaluate_best_hyperparameters(True)

    elif args.dream:
        from daneel.dream import DreamGAN

        for config in input_pars:
            gan = DreamGAN(config)
            gan.run()

    elif args.atmosphere == "retrieve":

        from daneel.atmosphere import AtmosphericRetrieval
        print("Running atmospheric retrieval...")
        for config in input_pars:
            retrieval = AtmosphericRetrieval(config)
            retrieval.run()
    elif args.atmosphere == "show":
        from daneel.atmosphere import AtmosphericRetrieval

        for config in input_pars:
            retrieval = AtmosphericRetrieval(config)
            retrieval.show()         
    
    elif args.atmosphere == "model":
        from daneel.atmosphere import forward_model
        print("Running atmospheric forward model...")
        for config in input_pars:
            model = Forward_Model(config)
            model.run()

    finish = datetime.now(timezone.utc)
    print(f"Daneel completed in {(finish - start).total_seconds():.2f}s")



if __name__ == "__main__":
    main()
