from programs.EfficientNetB3 import Evaluate
from programs.CancerEval import CancerEvaluate
from typing import Literal
import os
import json

class DetectCancer:
    def __init__(self):
        self.image_modality_type_path = os.path.join('Final-Models', 'cancer_modality.pth')

        self.ultrasound_modality_path = os.path.join('Final-Models', 'ultrasound_modality_detect.pth')
        self.mri_modality_path = os.path.join('Final-Models', 'mri_modality_detect.pth')

        self.b_us_path = os.path.join('Final-Models', 'best_breast_ultrasound_b0.pth')
        self.l_us_path = os.path.join('Final-Models', 'best_liver_us_b0.pth')
        self.t_us_path = os.path.join('Final-Models', 'thyroid_us_detect.pth')

        self.b_mri_path = os.path.join('Final-Models', 'breast_mri_detect.pth')
        self.l_mri_path = os.path.join('Final-Models', 'liver_mri_detect.pth')

        self.l_ct_path = os.path.join('Final-Models', 'liver_ct_detect.pth')

        with open(r'config\classes_idx.json', 'r') as f:
            self.config = json.load(f)
        
    def __load_modality_model__(self, model_config_name:str, path:str, num_class:int) -> Evaluate:
        return Evaluate(
            model_config_name=model_config_name,
            num_class=num_class,
            model_path=path
        )
        
    def __load_cancer_model__(self, path:str, num_class:int, efficientb0:bool = False) -> CancerEvaluate:
        return CancerEvaluate(
            num_class=num_class,
            model_path=path,
            efficientb0=efficientb0
        )

    def detect_image_modality(self, image_type: Literal['medicalimage', 'ultrasound', 'mri'], image_path: str, model_config_name: str, num_class: int = None):
        if image_type == 'medicalimage':
            medical_modality = self.__load_modality_model__(model_config_name, self.image_modality_type_path, num_class)
            return medical_modality.predict(image_path=image_path, k=1)
        
        elif image_type == 'ultrasound':
            ultrasound_modality = self.__load_modality_model__(model_config_name, self.ultrasound_modality_path, num_class)
            return ultrasound_modality.predict(image_path=image_path, k=1)
        
        elif image_type == 'mri':
            mri_modality = self.__load_modality_model__(model_config_name, self.mri_modality_path, num_class)
            return mri_modality.predict(image_path=image_path, k=1)
        
    def detect_cancer(self, image_type: Literal['ultrasound', 'mri', 'ct', 'xray'], organ_type: Literal['liver', 'breast', 'thyroid'], image_path:str, num_class:int = 1):
        if num_class != 1:
            num_class = 1
            
        if image_type == 'ultrasound':
            if organ_type == 'breast':
                b_us_model = self.__load_cancer_model__(path=self.b_us_path, num_class=num_class, efficientb0=True)
                return b_us_model.predict(image_path=image_path, threshold=0.5)
            
            elif organ_type == 'liver':
                l_us_model = self.__load_cancer_model__(path=self.l_us_path, num_class=num_class, efficientb0=True)
                return l_us_model.predict(image_path=image_path, threshold=0.5)
            
            elif organ_type == 'thyroid':
                t_us_model = self.__load_cancer_model__(path=self.t_us_path, num_class=num_class)
                return t_us_model.predict(image_path=image_path, threshold=0.5)
            
            else:
                return None
            
        elif image_type == 'ct':
            if organ_type == 'liver':
                l_ct_model = self.__load_cancer_model__(path=self.l_ct_path, num_class=num_class)
                return l_ct_model.predict(image_path=image_path, threshold=0.5)
            
            else:
                print("No model available because of no dataset.")
                return None
            
        elif image_type == 'mri':
            if organ_type == 'breast':
                b_mri_model = self.__load_cancer_model__(path=self.b_mri_path, num_class=num_class)
                return b_mri_model.predict(image_path=image_path, threshold=0.5)
            
            elif organ_type == 'liver':
                l_mri_model = self.__load_modality_model__('liver_mri_classification', self.l_mri_path, num_class=5)
                pred = l_mri_model.predict(image_path=image_path, k=1)
                
                if pred[0][0].lower() == "healthy":
                    return "No cancer"
                else:
                    return "Cancer"
            
            else:
                print("No model available because of no dataset.")
                return None
            
        elif image_type == 'xray':
            print("No model available because of no dataset.")
            return None
        
    def main(self):
        image_path = input('Enter image path: ')
        
        pred = self.detect_image_modality(image_type='medicalimage', image_path=image_path, model_config_name='image_classification', num_class=4)
        
        if pred[0][0].lower() == 'ultrasound':
            pred = self.detect_image_modality(image_type='ultrasound', image_path=image_path, model_config_name='ultrasound_image_classification', num_class=3)
            is_cancer = self.detect_cancer(image_type='ultrasound', organ_type=pred[0][0].lower(), image_path=image_path, num_class=1)
            print(is_cancer)
        
        elif pred[0][0].lower() == 'mri':
            pred = self.detect_image_modality(image_type='mri', image_path=image_path, model_config_name='mri_image_classification', num_class=2)
            is_cancer = self.detect_cancer(image_type='mri', organ_type=pred[0][0].lower(), image_path=image_path, num_class=1)
            print(is_cancer)
            
        elif pred[0][0].lower() == 'ct':
            is_cancer = self.detect_cancer(image_type='ct', organ_type='liver', image_path=image_path, num_class=1)
            print(is_cancer)
        
        elif pred[0][0].lower() == 'xray':
            print('xray')
        
if __name__ == '__main__':
    d = DetectCancer()
    d.main()