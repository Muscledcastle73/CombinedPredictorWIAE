import main
from types import SimpleNamespace
from datetime import datetime, timedelta
import torch
import numpy as np

start_date = datetime.strptime("2023-01-02", "%Y-%m-%d")
end_date = datetime.strptime("2023-01-19", "%Y-%m-%d")

for i in range(0, (end_date - start_date).days + 1, 1):
    current_date = (start_date + timedelta(days=i)).strftime("%Y-%m-%d")
    print("Day: " + str(i))

# start_date = datetime.strptime("2025-04-05", "%Y-%m-%d")
# end_date = datetime.strptime("2025-04-02", "%Y-%m-%d")
# dates = [start_date, end_date]
# for current_date in dates:
#     current_date = current_date.strftime("%Y-%m-%d")

    opt = SimpleNamespace(
        # data_path="data/NYISO_Jul_RTDA_Load.csv", # use these 2 lines for making the linear forecasts + residuals
        # dataset="NYISO_RTDA_load",

        data_path="data/NYISO_Jul_RTDA_Load.csv", # currently used this dataset which holds LONGIL data: RT_price, DA_price, load. Would need to make changes to run with NYISO data (6 variables)
        dataset="pricing_residuals",  # used to pull the right residuals in the data_loader.py
        data_bad=None,
        pred_step=12,       # how many timesteps in advance the combined prediction takes
        degree=4,
        block=100,
        stride=100,
        output_dim=1,
        hidden_dim=100,
        seq_len=36,        # tried 100, found 36 gave better results
        num_feature=3,
        filter_size=13,    # needed to be lowered from 40
        batch_size=60,
        epochs=100,
        lrD=0.00001,
        lrG=0.000001,
        num_critic=10,
        gp_coef_inn=0.1,
        coef_recons=0.1,
        gp_coef_recons=0.1,
        seed=1,
        sample_size=1000,
        univariate=False,
        date=current_date,
        combined_prediction_csv_name="nhghgj8-1_median_vs_true_seq_len_36.csv",  # name of the csv file that holds the combined prediction values. needs to be updated each run

        # Variables are for the linear prediction
        seq_len_linear=36,   # sequence length for the linear prediction
        dataset_linear="NYISO_RTDA_load",

        # generate residual data to train WIAE
        train_start_train_WIAE="2023-07-01 00:00:05",
        train_end_train_WIAE="2023-07-11 00:00:00",
        test_start_train_WIAE="2023-07-11 00:00:05",
        test_end_train_WIAE="2023-07-26 00:00:00",
        name_of_exported_training_data_for_WIAE="ghgjTrained_7-1_to_07-10_Tested_7-11_to_7-25_filtered_price.csv",

        # generate residual data and linear predictions to test WIAE
        train_start_test_WIAE="2023-07-01 00:00:05",
        train_end_test_WIAE="2023-07-26 00:00:00",
        test_start_test_WIAE="2023-07-26 00:00:05",
        test_end_test_WIAE="2023-07-31 22:00:00",  # can't change this value without having to change combined_prediction.load_price_truth()

        # prediction method "linear" or "naive" (both with a filter)
        prediction_type="linear",
    )

    torch.manual_seed(opt.seed)
    # np.random.seed(opt.seed)
    main.main(opt)

