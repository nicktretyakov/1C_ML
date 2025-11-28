use std::fs::File;
use std::io::prelude::*;
use std::sync::Arc;
use tokio::sync::Mutex;
use actix_web::{web, App, HttpResponse, HttpServer, Responder};
use serde::{Deserialize, Serialize};
#[cfg(windows)]
use com::runtime::{init_runtime, ComRc};
#[cfg(windows)]
use com::sys::{IID, CLSID};
use tokio::net::TcpListener;
use tokio_tungstenite::{accept_async, tungstenite::protocol::Message};
use tokio_tungstenite::tungstenite;
use futures_util::{StreamExt, SinkExt};
use tch::{nn, nn::Module, Device, Tensor};
use log::{info, error};
use rand;
use tokio_native_tls::TlsAcceptor;
use native_tls::{Certificate, Identity};
use std::fmt::Debug;
use tokio::task::{LocalSet, spawn_local};

// Structure for object (XML serialization)
#[derive(Debug)]
struct Object {
    field1: String,
    field2: i32,
}

// Function to write object to XML (1C-style)
fn object_to_xml(object: &Object) -> Result<(), std::io::Error> {
    let mut file = File::create("output.xml")?;
    let xml_string = format!(
        "<Object><Field1>{}</Field1><Field2>{}</Field2></Object>",
        object.field1, object.field2
    );
    file.write_all(xml_string.as_bytes())?;
    Ok(())
}

// Structure for data exchange
#[derive(Serialize, Deserialize, Debug)]
struct Data {
    field1: String,
    field2: i32,
}

// Structure for WebSocket exchange
#[derive(Serialize, Deserialize, Debug)]
struct ExchangeData {
    id: u32,
    input: Vec<f32>,
    output: Vec<f32>,
}

// COM interface trait for 1C (stub, replace with real impl)
#[cfg(windows)]
trait OneCInterface: com::Interface {
    fn get_data(&self) -> Vec<f32>;
    fn send_data(&self, data: Vec<f32>);
}

// Init ML model
fn init_ml_model() -> nn::Sequential {
    let device = Device::Cpu;
    let mut vs = nn::VarStore::new(device);
    let model = nn::seq()
        .add(nn::linear(&vs.root(), 10, 128, Default::default()))
        .add_fn(|x| x.relu())
        .add(nn::linear(&vs.root(), 128, 10, Default::default()));
    vs.load("model.pt").expect("Failed to load model");
    model
}

// Process data with ML
fn process_with_ml(model: &nn::Sequential, input: Vec<f32>) -> Vec<f32> {
    let input_tensor = Tensor::f_from_slice(&input).unwrap()
        .reshape(&[1, input.len() as i64])
        .to_device(Device::Cpu);
    let output = model.forward(&input_tensor);
    Vec::<f32>::try_from(output.squeeze()).unwrap()
}

// HTTP POST handler
async fn handle_post(data: web::Json<Data>) -> impl Responder {
    println!("Received POST: {:?}", data);
    // Add 1C logic here (e.g., via COM or OData)
    HttpResponse::Ok().body("Data received")
}

// REST/OData GET handler
async fn get_data() -> impl Responder {
    // Fetch from 1C OData or db
    let data = Data {
        field1: String::from("Value1"),
        field2: 42,
    };
    HttpResponse::Ok().json(data)
}

// WebSocket handler for Windows
#[cfg(windows)]
async fn handle_websocket_windows<R, W>(
    mut read: R,
    write: Arc<Mutex<W>>,
    one_c: Arc<Mutex<ComRc<dyn OneCInterface>>>,
    model: Arc<nn::Sequential>,
)
where
    R: StreamExt<Item = Result<Message, tungstenite::Error>> + Unpin,
    W: SinkExt<Message> + Unpin,
    <W as futures_util::Sink<Message>>::Error: Debug,
{
    info!("New WebSocket connection");
    while let Some(msg) = read.next().await {
        match msg {
            Ok(Message::Text(text)) => {
                let data: ExchangeData = serde_json::from_str(&text).expect("JSON parse error");
                info!("Received: {:?}", data);
                let processed = process_with_ml(&model, data.input.clone());
                let one_c_lock = one_c.lock().await;
                one_c_lock.send_data(processed.clone());
                let response = ExchangeData {
                    id: data.id,
                    input: data.input,
                    output: processed,
                };
                let json = serde_json::to_string(&response).unwrap();
                let mut write_lock = write.lock().await;
                write_lock.send(Message::Text(json)).await.expect("send failed");
            }
            Ok(Message::Close(_)) => break,
            Err(e) => error!("WebSocket error: {}", e),
            _ => {}
        }
    }
}

// WebSocket handler for non-Windows
#[cfg(not(windows))]
async fn handle_websocket_linux<R, W>(
    mut read: R,
    write: Arc<Mutex<W>>,
    model: Arc<nn::Sequential>,
)
where
    R: StreamExt<Item = Result<Message, tungstenite::Error>> + Unpin,
    W: SinkExt<Message> + Unpin,
    <W as futures_util::Sink<Message>>::Error: Debug,
{
    info!("New WebSocket connection");
    while let Some(msg) = read.next().await {
        match msg {
            Ok(Message::Text(text)) => {
                let data: ExchangeData = serde_json::from_str(&text).expect("JSON parse error");
                info!("Received: {:?}", data);
                let processed = process_with_ml(&model, data.input.clone());
                let response = ExchangeData {
                    id: data.id,
                    input: data.input,
                    output: processed,
                };
                let json = serde_json::to_string(&response).unwrap();
                let mut write_lock = write.lock().await;
                write_lock.send(Message::Text(json)).await.expect("send failed");
            }
            Ok(Message::Close(_)) => break,
            Err(e) => error!("WebSocket error: {}", e),
            _ => {}
        }
    }
}

// Poll 1C and send via WebSocket for Windows
#[cfg(windows)]
async fn poll_one_c_windows<W>(
    one_c: Arc<Mutex<ComRc<dyn OneCInterface>>>,
    ws_sender: Arc<Mutex<W>>,
    model: Arc<nn::Sequential>,
)
where
    W: SinkExt<Message> + Unpin,
    <W as futures_util::Sink<Message>>::Error: Debug,
{
    loop {
        let data = {
            let one_c_lock = one_c.lock().await;
            one_c_lock.get_data()
        };
        let processed = process_with_ml(&model, data.clone());
        let exchange = ExchangeData {
            id: rand::random::<u32>(),
            input: data,
            output: processed,
        };
        let json = serde_json::to_string(&exchange).unwrap();
        let mut ws_lock = ws_sender.lock().await;
        ws_lock.send(Message::Text(json)).await.expect("send failed");
        tokio::time::sleep(tokio::time::Duration::from_secs(5)).await;
    }
}

// Poll 1C and send via WebSocket for non-Windows
#[cfg(not(windows))]
async fn poll_one_c_linux<W>(
    ws_sender: Arc<Mutex<W>>,
    model: Arc<nn::Sequential>,
)
where
    W: SinkExt<Message> + Unpin,
    <W as futures_util::Sink<Message>>::Error: Debug,
{
    loop {
        let data = vec![]; // Dummy on non-Windows; replace with OData fetch if needed
        let processed = process_with_ml(&model, data.clone());
        let exchange = ExchangeData {
            id: rand::random::<u32>(),
            input: data,
            output: processed,
        };
        let json = serde_json::to_string(&exchange).unwrap();
        let mut ws_lock = ws_sender.lock().await;
        ws_lock.send(Message::Text(json)).await.expect("send failed");
        tokio::time::sleep(tokio::time::Duration::from_secs(5)).await;
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    env_logger::init();
    info!("Starting system...");

    // Example XML write
    let obj = Object { field1: "Value1".to_string(), field2: 42 };
    object_to_xml(&obj).unwrap();

    // COM init (Windows only)
    #[cfg(windows)]
    let one_c: Arc<Mutex<ComRc<dyn OneCInterface>>> = {
        init_runtime().expect("COM init failed");
        let one_c_inner: ComRc<dyn OneCInterface> = ComRc::create_clsid(
            &CLSID::from_str("{181E893D-73A4-4722-B61D-D604B3D67D47}").unwrap(),
            &IID::from_str("{YOUR_1C_IID}").unwrap(),
        ).expect("Failed to create 1C COM");
        Arc::new(Mutex::new(one_c_inner))
    };

    // ML model
    let model = Arc::new(init_ml_model());

    // TLS setup (optional; comment out for non-secure)
    let cert_pem = std::fs::read("server.crt")?;
    let key_pem = std::fs::read("server.key")?;
    let _cert = Certificate::from_pem(&cert_pem)?; // Validate cert
    let identity = Identity::from_pkcs8(&cert_pem, &key_pem)?;
    let acceptor = native_tls::TlsAcceptor::builder(identity).build()?;
    let tls_acceptor = TlsAcceptor::from(acceptor);

    // LocalSet for !Send futures
    let local = LocalSet::new();

    local.run_until(async {
        // HTTP/REST server (spawn_local for !Send Actix types)
        let http_handle = spawn_local(|| async move -> Result<_, Box<dyn std::error::Error>> {
            HttpServer::new(|| {
                App::new()
                    .route("/post", web::post().to(handle_post))
                    .route("/odata/Data", web::get().to(get_data))
            })
            .bind("127.0.0.1:8080")?
            .run()
            .await?;
            Ok(())
        });

        // WebSocket listener
        let listener = TcpListener::bind("127.0.0.1:8080").await?;
        info!("Server on 127.0.0.1:8080");

        while let Ok((stream, _)) = listener.accept().await {
            // Apply TLS if enabled
            let inner_stream = tls_acceptor.accept(stream).await?;

            // Upgrade to WebSocket
            let ws_stream = accept_async(inner_stream).await?;

            // Split and share write
            let (write, read) = ws_stream.split();
            let ws_sender = Arc::new(Mutex::new(write));

            #[cfg(windows)]
            let one_c_clone = one_c.clone();

            let model_clone = model.clone();

            // Spawn handlers with spawn_local
            #[cfg(windows)]
            spawn_local(handle_websocket_windows(read, ws_sender.clone(), one_c_clone, model_clone.clone()));
            #[cfg(not(windows))]
            spawn_local(handle_websocket_linux(read, ws_sender.clone(), model_clone.clone()));

            #[cfg(windows)]
            spawn_local(poll_one_c_windows(one_c_clone, ws_sender, model_clone));
            #[cfg(not(windows))]
            spawn_local(poll_one_c_linux(ws_sender, model_clone));
        }

        let res = http_handle.await?;
        res?;
        Ok::<(), Box<dyn std::error::Error>>(())
    }).await?;

    Ok(())
}