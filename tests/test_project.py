"""Run from repository root: python -m unittest discover -s tests -v."""
from pathlib import Path
import hashlib
import json
import unittest
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, confusion_matrix
from streamlit.testing.v1 import AppTest
from risk_engine import priority_for, predict_booking, scenario

ROOT=Path(__file__).resolve().parents[1]
R=json.loads((ROOT/"results.json").read_text())

class DataModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=pd.read_csv(ROOT/"hotel_bookings.csv")
        cls.data=pd.read_csv(ROOT/"hotels_cleaned.csv")
        cls.scored=pd.read_csv(ROOT/"scored_test.csv",float_precision="round_trip")

    def test_source_and_quality(self):
        self.assertEqual(hashlib.sha256((ROOT/"hotel_bookings.csv").read_bytes()).hexdigest(),
                         "7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06")
        self.assertEqual(self.raw.shape,(119390,32))
        self.assertEqual(int(self.raw.is_canceled.sum()),44224)
        self.assertEqual(int(self.raw.duplicated().sum()),31994)
        eligible=self.data.loc[(self.data.guests>0)&(self.data.adr>=0)]
        self.assertEqual(len(eligible),119209)
        self.assertAlmostEqual(eligible.value.sum(),R["value"],places=2)

    def test_saved_predictions_and_metrics(self):
        s=self.scored
        self.assertEqual(len(s),24191)
        self.assertTrue(s.probability.between(0,1).all())
        self.assertEqual(confusion_matrix(s.is_canceled,s.probability>=.5).tolist(),
                         R["models"][R["best"]]["confusion"])
        self.assertAlmostEqual(roc_auc_score(s.is_canceled,s.probability),R["models"][R["best"]]["auc"],places=11)
        self.assertAlmostEqual(brier_score_loss(s.is_canceled,s.probability),R["models"][R["best"]]["brier"],places=11)
        np.testing.assert_allclose(s.probability*s.value,s.exposure,rtol=1e-10,atol=1e-8)

    def test_financial_priority(self):
        s=self.scored
        priorities=[priority_for(p,v,R["prob_thresholds"],R["value_thresholds"])
                    for p,v in zip(s.probability,s.value)]
        np.testing.assert_array_equal(priorities,s.priority)
        n=int(np.ceil(.1*len(s)))
        gross=(s.value*s.is_canceled).sum()
        top=s.sort_values(["priority","exposure"],ascending=[True,False]).head(n)
        self.assertAlmostEqual((top.value*top.is_canceled).sum()/gross,R["coverage"][1]["hybrid"],places=11)
        self.assertAlmostEqual(s.nlargest(n,"exposure").exposure.sum()/s.exposure.sum(),R["frci"],places=11)
        self.assertEqual(scenario(1000,.2),200)

    def test_live_prediction_function(self):
        model=joblib.load(ROOT/"model.joblib")
        row=self.data.loc[(self.data.guests>0)&(self.data.adr>=0),R["features"]].iloc[0].to_dict()
        out=predict_booking(model,row,R)
        self.assertTrue(0<=out["probability"]<=1)
        self.assertIn(out["priority"],(1,2,3,4))
        self.assertAlmostEqual(out["exposure"],out["value"]*out["probability"])
        row["guests"]=0
        with self.assertRaises(ValueError): predict_booking(model,row,R)

class AppTests(unittest.TestCase):
    def test_all_pages_and_interactions(self):
        app=AppTest.from_file(str(ROOT/"HotelIQ_App.py"),default_timeout=30).run()
        pages=app.sidebar.radio[0].options
        self.assertEqual(len(pages),8)
        for page in pages:
            with self.subTest(page=page):
                app.sidebar.radio[0].set_value(page).run()
                self.assertFalse(app.exception,[e.message for e in app.exception])
                if page=="Booking Risk Predictor":
                    app.button[0].click().run()
                    self.assertFalse(app.exception,[e.message for e in app.exception])
                    self.assertIn("Cancellation probability",[m.label for m in app.metric])
                if page=="Risk & Action Center":
                    app.multiselect[0].set_value([1]).run()
                    self.assertFalse(app.exception,[e.message for e in app.exception])
                    self.assertEqual(int(app.metric[0].value.replace(",","")),int((pd.read_csv(ROOT/"scored_test.csv",float_precision="round_trip").priority==1).sum()))
                if page=="Revenue Protection Simulator":
                    app.number_input[0].set_value(1000).run()
                    app.slider[0].set_value(30).run()
                    self.assertFalse(app.exception,[e.message for e in app.exception])
                    self.assertEqual(app.metric[0].value,"€300")

if __name__=="__main__":
    unittest.main()
