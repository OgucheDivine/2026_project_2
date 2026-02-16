import streamlit as st
import pandas as pd
import joblib

@st.cache_resource
def load_models():
    model_1=joblib.load('model_1.pkl')
    model_2=joblib.load('model_1.pkl')
    return model_1,model_2

def process_data(hora,x_l5w,x_l5d,x_l5l,x_l5gs,x_l5gc,x_l5sh,x_l5sf,x_l5st,x_l5stf,x_l5gd,x_l5p,y_l5w,y_l5d,y_l5l,y_l5gs,y_l5gc,y_l5sh,y_l5sf,y_l5st,y_l5stf,y_l5gd,y_l5p,l5pd,l5gdd):
    data=[hora[0],x_l5w,x_l5d,x_l5l,x_l5gs,x_l5gc,x_l5sh,x_l5sf,x_l5st,x_l5stf,x_l5gd,x_l5p,y_l5w,y_l5d,y_l5l,y_l5gs,y_l5gc,y_l5sh,y_l5sf,y_l5st,y_l5stf,y_l5gd,y_l5p,l5pd,l5gdd]
    index=['hora_x', 'last_5_wins_x', 'last_5_draws_x', 'last_5_loss_x',
       'last_5_goalsscored_x', 'last_5_goalsconceded_x', 'last_5_mainshots_x',
       'last_5_secondshots_x', 'last_5_mainshotsontarget_x',
       'last_5_secondshotsontarget_x', 'last_5_goal_diff_x', 'last_5_points_x',
       'last_5_wins_y', 'last_5_draws_y', 'last_5_loss_y',
       'last_5_goalsscored_y', 'last_5_goalsconceded_y', 'last_5_mainshots_y',
       'last_5_secondshots_y', 'last_5_mainshotsontarget_y',
       'last_5_secondshotsontarget_y', 'last_5_goal_diff_y', 'last_5_points_y',
       'last_5_points_diff', 'last_5_gd_diff']
    df=pd.DataFrame(data,index=index).T
    print(df)
    df=preproccesor.transform(df)
    return df

def predict_vals(model,data):
    result='No Win' if model.predict(data)==0 else "Win"
    w_prob,not_w_prob=model.predict_proba(data)[0][0],model.predict_proba(data)[0][1]
    return result,float(w_prob),float(not_w_prob)
    

model_1,model_2=load_models()
preproccesor=joblib.load('preprocessor.pkl')



#sidebar

model_name=st.sidebar.selectbox('Select your model:',options=['Model 1',"Model 2"])
st.sidebar.write('Model 1 is fine tuned for general performance')
st.sidebar.write("Model 2 is fine tuned for more precision")

##Body
st.title("English Football Win Prediction System",text_alignment='center')
st.markdown(f"<p style='text-align:center;'>Currently using {model_name}</p>",unsafe_allow_html=True)
#<br>change model by tapping the arrow on the top left corner

#Team1 stats

st.markdown(f"<h5 style='text-align:center;'>Team1 stats</h5>",unsafe_allow_html=True)

x_l5w=st.slider('Last 5 wins',max_value=5,value=2)
x_l5d=st.slider('Last 5 draws',max_value=5,value=2)
x_l5l=st.slider('Last 5 loss',max_value=5,value=1)

x_l5gs=st.slider('Last 5 goals scored',max_value=25,value=10)
x_l5gc=st.slider('Last 5 goals conceded',max_value=25,value=10)

x_l5sh=st.slider('Last 5 goals shots',max_value=150,value=50)
x_l5sf=st.slider('Last 5 goals shots faced',max_value=150,value=50)

x_l5st=st.slider('Last 5 goals shots on target',max_value=100,value=20)
x_l5stf=st.slider('Last 5 goals shots on target faced',max_value=100,value=20)

x_l5gd=x_l5gs-x_l5gc
x_l5p=(3*x_l5w)+x_l5d

hora=st.selectbox('Location',['Home','Away'])

#Team 2 stats

st.markdown(f"<h5 style='text-align:center;'>Team 2 stats</h5>",unsafe_allow_html=True)

y_l5w=st.slider('Last 5 wins ',max_value=5,value=2)
y_l5d=st.slider('Last 5 draws ',max_value=5,value=2)
y_l5l=st.slider('Last 5 loss ',max_value=5,value=1)

y_l5gs=st.slider('Last 5 goals scored ',max_value=25,value=10)
y_l5gc=st.slider('Last 5 goals conceded ',max_value=25,value=10)

y_l5sh=st.slider('Last 5 goals shots ',max_value=150,value=50)
y_l5sf=st.slider('Last 5 goals shots faced ',max_value=150,value=50)

y_l5st=st.slider('Last 5 goals shots on target ',max_value=100,value=20)
y_l5stf=st.slider('Last 5 goals shots on target faced ',max_value=100,value=20)

y_l5gd=y_l5gs-y_l5gc
y_l5p=(3*y_l5w)+y_l5d

l5pd=x_l5p-y_l5p
l5gdd=x_l5gd-y_l5gd

prediction=0
if st.button("Predict"):
    data=process_data(hora,x_l5w,x_l5d,x_l5l,x_l5gs,x_l5gc,x_l5sh,x_l5sf,x_l5st,x_l5stf,x_l5gd,x_l5p,y_l5w,y_l5d,y_l5l,y_l5gs,y_l5gc,y_l5sh,y_l5sf,y_l5st,y_l5stf,y_l5gd,y_l5p,l5pd,l5gdd)
    prediction,not_w_prob,w_prob=predict_vals(model_1,data)

    col1, col2, col3 = st.columns([1,2,1])
    with col2:
        st.markdown(f"<div style='border: 1px dotted black; padding: 10px; text-align: center;'>Prediction: {prediction} <br>Win probability:{(w_prob*100):.1f}% </div>", unsafe_allow_html=True)

        